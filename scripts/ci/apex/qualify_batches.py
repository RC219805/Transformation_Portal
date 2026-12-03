"""Qualify the hosted real DA3 CPU batch vector before any budget is bound."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from transformation_portal.core.security.model_lock import resolve_model_lock_revision
from transformation_portal.metrics.contracts import Observation
from transformation_portal.metrics.measurement import MIN_SAMPLES, assess_measurements, validate_measurement_identities
from transformation_portal.metrics.performance_capsule import DEFAULT_BUCKETS, PerformanceCapsule

RECIPE_VERSIONS = ("v1", "v2")
REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_IDS = ("apex_test_aerial", "apex_test_interior", "apex_test_pool")
MODEL_REPO = "depth-anything/DA3METRIC-LARGE"
UNIT = "batch_wall_seconds"


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _runner_evidence(directory: Path, revision: str, contract: dict) -> dict:
    runner = (directory / "runner.txt").read_text(encoding="utf-8").splitlines()
    if "runner_label=ubuntu-latest" not in runner or "hf_hub_offline=1" not in runner:
        raise ValueError(f"{directory}: missing intended runner or offline model evidence")
    model_lock = (directory / "model-lock.txt").read_text(encoding="utf-8").split()
    if model_lock != [MODEL_REPO, revision]:
        raise ValueError(f"{directory}: model does not match the locked DA3 Metric revision")
    runtime = _read_json(directory / "runtime-authority.json")
    if (
        not isinstance(runtime, dict)
        or runtime.get("schema") != "tp.da3.runtime-authority.v1"
        or runtime.get("platform_system") != "Linux"
        or runtime.get("profile") != "baseline"
        or runtime.get("python_version") != "3.11"
        or runtime.get("cache_authority_enabled") is not False
        or runtime.get("dependency_lock_sha256") != contract["dependency_lock_sha256"]
        or runtime.get("source_revision") != contract["source_revision"]
    ):
        raise ValueError(f"{directory}: invalid baseline Linux runtime evidence")
    packages = _read_json(directory / "runtime-packages.json")
    if not isinstance(packages, list) or not any(
        package.get("name", "").lower() == "torch" and package.get("version") for package in packages
    ):
        raise ValueError(f"{directory}: missing isolated Torch package version")
    return {
        "runner": runner,
        "runtime": runtime,
        "runtime_packages": packages,
        "model": {"repo": MODEL_REPO, "revision": revision},
        "os_page_cache_residency": "unknown",
    }


def _batch_capsules(
    path: Path, recipe: str, run_id: str, commit_sha: str, fixture_sha256: dict[str, str]
) -> list[PerformanceCapsule]:
    observation = Observation.from_dict(_read_json(path))
    spec = observation.run_spec
    if (spec.run_id, spec.commit_sha, spec.workflow_version, spec.zones, spec.backend_id, spec.device, observation.zone) != (
        run_id,
        commit_sha,
        recipe,
        ["local"],
        "da3",
        "cpu",
        "local",
    ) or observation.has_errors:
        raise ValueError(f"{path}: batch does not match the current run and recipe")
    capsules = observation.capsules
    expected_inputs = {image_id: digest[:16] for image_id, digest in fixture_sha256.items()}
    actual_inputs = {capsule.image_id: capsule.input_hash for capsule in capsules}
    if len(capsules) != len(expected_inputs) or actual_inputs != expected_inputs:
        raise ValueError(f"{path}: expected all three checked-in qualification fixtures")
    identity = capsules[0].measurement_id
    total = observation.phase_timings.get("authoritative_batch_total")
    config_hash = observation.resource_metadata.get("recipe_sha256", "")
    if not identity or not re.fullmatch(r"[0-9a-f]{64}", config_hash):
        raise ValueError(f"{path}: missing batch identity or recipe digest")
    for capsule in capsules:
        if (
            capsule.measurement_id != identity
            or capsule.measurement_unit != UNIT
            or capsule.config_hash != config_hash
            or not re.fullmatch(r"[0-9a-f]{64}", capsule.workload_id or "")
            or capsule.timings["total"] != total
            or capsule.is_synthetic
            or (capsule.workflow_version, capsule.zone, capsule.backend_id, capsule.device, capsule.model_variant)
            != (recipe, "local", "da3", "cpu", "da3-metric")
            or capsule.dtype != "float32"
        ):
            raise ValueError(f"{path}: incompatible capsule in real DA3 CPU batch")
    return capsules


def qualify_batches(input_dir: Path, run_id: str, commit_sha: str) -> dict:
    directories = {recipe: input_dir / "qualification" / recipe for recipe in RECIPE_VERSIONS}
    paths = {
        recipe: [
            directories[recipe] / f"batch-{index:02d}" / f"observation_{recipe}_local.json"
            for index in range(1, MIN_SAMPLES + 1)
        ]
        for recipe in RECIPE_VERSIONS
    }
    expected = {path for recipe_paths in paths.values() for path in recipe_paths}
    actual = set(input_dir.rglob("observation_*.json"))
    if actual != expected:
        raise ValueError(
            f"Expected {MIN_SAMPLES} observations per recipe; "
            f"missing={len(expected - actual)}, unexpected={len(actual - expected)}"
        )

    revision = resolve_model_lock_revision(MODEL_REPO, None, strict=True)
    runtime_contract = _read_json(REPO_ROOT / "config" / "da3_runtime_identity_contract.json")
    fixture_sha256 = {
        image_id: hashlib.sha256(
            (REPO_ROOT / "tests" / "fixtures" / "apex_images" / f"{image_id}.jpg").read_bytes()
        ).hexdigest()
        for image_id in FIXTURE_IDS
    }
    # The existing catch-all bucket has no budget binding. Reuse its canonical
    # identity and context assessment without creating a batch threshold.
    unbound_bucket = next(bucket for bucket in DEFAULT_BUCKETS if bucket.name == "unknown")
    recipes = {}
    all_capsules = []
    for recipe, recipe_paths in paths.items():
        batches = [_batch_capsules(path, recipe, run_id, commit_sha, fixture_sha256) for path in recipe_paths]
        capsules = [capsule for batch in batches for capsule in batch]
        all_capsules.extend(capsules)
        assessment, _ = assess_measurements(capsules, unbound_bucket)
        if assessment["independent_count"] != MIN_SAMPLES or assessment["reason"] != "unbound_or_incompatible_budget":
            raise ValueError(
                f"{recipe}: expected {MIN_SAMPLES} distinct batches in one context "
                f"(observed {assessment['independent_count']}; {assessment['reason']})"
            )
        recipes[recipe] = {
            "measurement_unit": UNIT,
            "independent_count": assessment["independent_count"],
            "workload_id": assessment["workload_id"],
            "context_id": assessment["context_id"],
            "recipe_sha256": capsules[0].config_hash,
            "observations": [
                {
                    "measurement_id": batch[0].measurement_id,
                    "batch_wall_seconds": batch[0].timings["total"],
                    "path": path.relative_to(input_dir).as_posix(),
                }
                for path, batch in zip(recipe_paths, batches, strict=True)
            ],
            "execution_environment": _runner_evidence(directories[recipe], revision, runtime_contract),
        }
    validate_measurement_identities(all_capsules)
    return {
        "schema": "tp.apex.qualification.v1",
        "run_id": run_id,
        "commit_sha": commit_sha,
        "budget_status": "unbound",
        "fixture_sha256": fixture_sha256,
        "recipes": recipes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = qualify_batches(args.input_dir, args.run_id, args.commit_sha)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"::error::APEX qualification evidence is invalid: {exc}")
        return 1
    for recipe, evidence in report["recipes"].items():
        print(f"{recipe}: {evidence['independent_count']} independent batches, workload={evidence['workload_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
