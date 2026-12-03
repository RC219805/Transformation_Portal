"""Measure private managed Review and admission pressure on disposable services."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import math
import shutil
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from transformation_portal.ingest.canonical_json import dumps_json
from transformation_portal.photographic_delivery import managed_qualification as managed
from transformation_portal.photographic_delivery import qualification as offline

SCHEMA = "tp.photo.managed_pressure.v1"
MODULE = "transformation_portal.photographic_delivery.managed_pressure"
FIXTURE_RESERVE_BYTES = 256 * offline.MIB
EXPECTED_DATABASE_REVISION = "0010_upload_receipts"
DATABASE_LOCK = 0x5450505245535355
IMPLEMENTATION = ("managed_pressure.py", "managed_pressure_ledger.py", "managed_pressure_review.py")
SETTINGS_BOUNDS = {"history_per_state": (1, 25), "descriptor_regions": (1, 256), "submissions": (5, 8)}


def _settings(values: dict[str, int]) -> dict[str, int]:
    if set(values) != set(SETTINGS_BOUNDS):
        raise ValueError("Pressure settings must declare history, descriptor regions, and concurrent submissions")
    for name, (minimum, maximum) in SETTINGS_BOUNDS.items():
        value = values[name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"Pressure setting {name} must be an integer from {minimum} to {maximum}")
    return values.copy()


def _database_url() -> Any:
    from sqlalchemy.engine import make_url

    url = make_url(managed._database_url())
    try:
        loopback = ipaddress.ip_address(url.host or "").is_loopback
    except ValueError:
        loopback = False
    if not loopback or not url.port or not 1 <= url.port <= 65535 or url.query:
        raise ValueError("Pressure requires a literal loopback Postgres *_test endpoint with no connection overrides")
    return url


@asynccontextmanager
async def _exclusive_empty_database() -> AsyncIterator[dict[str, Any]]:
    import asyncpg

    url = _database_url()
    dsn = url.set(drivername="postgresql").render_as_string(hide_password=False)
    try:
        connection = await asyncpg.connect(dsn, timeout=8, command_timeout=10)
    except (OSError, TimeoutError, asyncpg.PostgresError):
        raise RuntimeError("Pressure could not connect to the dedicated Postgres database") from None
    try:
        if not await connection.fetchval("SELECT pg_try_advisory_lock($1::bigint)", DATABASE_LOCK):
            raise ValueError("Pressure database already has an active qualification owner")
        async with connection.transaction(readonly=True):
            actual = await connection.fetchrow("SELECT current_database() AS database, current_schema() AS schema")
            if actual["database"] != url.database or actual["schema"] != "public":
                raise ValueError("Pressure database identity differs from the dedicated public test schema")
            try:
                revisions = await connection.fetch("SELECT version_num FROM public.alembic_version")
            except asyncpg.UndefinedTableError:
                raise ValueError("Pressure database must be migrated through 0010_upload_receipts") from None
            if [row["version_num"] for row in revisions] != [EXPECTED_DATABASE_REVISION]:
                raise ValueError("Pressure database must be migrated through 0010_upload_receipts")
            tables = await connection.fetch(
                "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
            )
            for row in tables:
                identifier = row["tablename"].replace('"', '""')
                if await connection.fetchval(f'SELECT EXISTS (SELECT 1 FROM public."{identifier}")'):
                    raise ValueError("Pressure requires a fresh database with empty application tables")
        yield {"backend": "postgres", "revision": EXPECTED_DATABASE_REVISION, "empty_before_run": True}
    finally:
        # Closing this private connection releases the session advisory lock.
        await connection.close(timeout=5)


async def _database_preflight() -> dict[str, Any]:
    async with _exclusive_empty_database() as identity:
        return identity


def _implementation() -> dict[str, str]:
    parent = Path(__file__).resolve().parent
    return {filename: hashlib.sha256((parent / filename).read_bytes()).hexdigest() for filename in IMPLEMENTATION}


def _checkout() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[3]
    commit, tree = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD", "HEAD^{tree}"], text=True, timeout=10
    ).splitlines()
    return {"base_commit": commit, "base_tree": tree}


def _manifest_identity(path: Path) -> str:
    return hashlib.sha256(offline._canonical(offline._read_json(path, managed.MAX_REPORT_BYTES))).hexdigest()


def _pressure_storage(baseline: dict[str, Any], output_parent: Path, publication_root: Path) -> dict[str, Any]:
    scratch = baseline["scratch_reservation_bytes"] + FIXTURE_RESERVE_BYTES
    config = baseline["config"]
    reserved = config["interactive_scratch_bytes"] + config["scratch_floor_bytes"]
    required = scratch + reserved
    filesystems: dict[int, dict[str, Any]] = {}
    for role, path in (("output", output_parent), ("publication", publication_root)):
        device = path.stat().st_dev
        if device not in filesystems:
            available = shutil.disk_usage(path).free
            filesystems[device] = {
                "device": device,
                "roles": [],
                "free_bytes": available,
                "required_bytes": required,
                "deficit_bytes": max(0, required - available),
            }
        filesystems[device]["roles"].append(role)
    reasons = list(baseline["blocking_reasons"])
    if scratch > config["scratch_bytes"] - config["interactive_scratch_bytes"]:
        reasons.append("scratch_operation_limit")
    if any(row["deficit_bytes"] for row in filesystems.values()):
        reasons.append("physical_scratch_headroom")
    return {
        "scratch_reservation_bytes": scratch,
        "pressure_fixture_reserve_bytes": FIXTURE_RESERVE_BYTES,
        "interactive_and_floor_bytes": reserved,
        "filesystems": list(filesystems.values()),
        "blocking_reasons": list(dict.fromkeys(reasons)),
    }


async def _pressure_run(root: Path, specification: dict[str, Any]) -> dict[str, Any]:
    async with _exclusive_empty_database():
        return await managed._managed_run(root, specification)


def _pressure_specification(path: Path, specification_sha256: str) -> dict[str, Any]:
    specification = managed._read_bound_specification(path, specification_sha256)
    _settings(specification["pressure"])
    if (
        specification.get("provider") != "canonical-s3"
        or specification.get("scenario") != "success"
        or specification.get("repeats") != 1
        or specification.get("concurrent_inspection") is not True
        or specification.get("concurrent_thumbnails") is not True
        or specification["pressure_implementation"] != _implementation()
    ):
        raise ValueError("Pressure requires its exact canonical companion specification")
    return specification


def _worker(path: Path, specification_sha256: str) -> None:
    specification = _pressure_specification(path, specification_sha256)
    managed._worker(path, run=_pressure_run, validated_spec=specification)
    if specification["pressure_implementation"] != _implementation():
        raise ValueError("Pressure implementation changed during measurement")


def _verify(path: Path, specification_sha256: str) -> None:
    specification = _pressure_specification(path, specification_sha256)
    managed._verify(path, validated_spec=specification)
    if specification["pressure_implementation"] != _implementation():
        raise ValueError("Pressure implementation changed during verification")


def qualify_pressure(
    manifest: Path,
    output: Path,
    expected_profile_identity: str,
    *,
    canonical_plan: Path,
    canonical_bindings: Path,
    s3_publication_root: Path,
    s3_container: str,
    history_per_state: int,
    descriptor_regions: int = 256,
    submissions: int = 5,
    preflight_only: bool = False,
    process_timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Run a separate bounded pressure experiment without qualifying a release profile."""
    settings = _settings(
        {"history_per_state": history_per_state, "descriptor_regions": descriptor_regions, "submissions": submissions}
    )
    if type(preflight_only) is not bool:
        raise ValueError("Pressure preflight selection must be boolean")
    _database_url()
    output = output.expanduser().absolute()
    implementation = _implementation()
    checkout = _checkout()
    manifest_identity = _manifest_identity(manifest)
    baseline = managed.qualify(
        manifest,
        output,
        expected_profile_identity,
        repeats=1,
        concurrent_thumbnails=True,
        preflight_only=True,
        provider="canonical-s3",
        canonical_plan=canonical_plan,
        canonical_bindings=canonical_bindings,
        s3_publication_root=s3_publication_root,
        s3_container=s3_container,
        process_timeout_seconds=process_timeout_seconds,
    )
    if _manifest_identity(manifest) != manifest_identity:
        raise ValueError("Pressure manifest changed during preflight")
    storage = _pressure_storage(baseline, output.parent, s3_publication_root)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "blocked" if storage["blocking_reasons"] else "planned",
        "scope": "private_canonical_review_and_postgres_admission_pressure",
        "managed_profile_qualification": "not_established",
        "production_flags_changed": False,
        "checkout": checkout,
        "manifest_sha256": manifest_identity,
        "pressure_implementation": implementation,
        "pressure_settings": settings,
        "storage": storage,
        "blocking_reasons": storage["blocking_reasons"],
    }
    report_path = output / "pressure.json"
    offline._write_json(report_path, report)
    try:
        report["database"] = asyncio.run(_database_preflight())
        if report["status"] == "planned" and not preflight_only:
            sources = managed._manifest(manifest)
            authority = managed._canonical_authority(canonical_plan, canonical_bindings)
            if (
                _manifest_identity(manifest) != manifest_identity
                or [row["bound"]["sha256"] for row in sources] != baseline["source_sha256"]
                or any(authority[key] != baseline["canonical_authority"][key] for key in ("plan_sha256", "bindings_sha256"))
            ):
                raise ValueError("Pressure source authorities changed after preflight")
            specification = {
                "runtime": baseline["runtime"],
                "sources": sources,
                "repeats": 1,
                "concurrent_inspection": True,
                "concurrent_thumbnails": True,
                "scenario": "success",
                "process_timeout_seconds": process_timeout_seconds,
                "provider": "canonical-s3",
                "canonical_authority": authority,
                "s3_publication_root": str(s3_publication_root),
                "service_namespace": uuid.uuid4().hex,
                "pressure": settings,
                "pressure_implementation": implementation,
            }
            digest = managed._specification_sha256(specification)
            offline._write_json(output / "specification.json", specification)
            report["specification_sha256"] = digest
            process = {
                "memory_limit": 12 * offline.GIB,
                "scratch_limit": storage["scratch_reservation_bytes"],
                "timeout": process_timeout_seconds,
                "module": MODULE,
                "specification_sha256": digest,
            }
            with offline._supervisor_signals():
                observed = managed._run_process(output, "_worker", **process)
                result = offline._read_json(output / "managed-result.json", managed.MAX_REPORT_BYTES)
                pressure = result.get("pressure", {})
                if (
                    result.get("specification_sha256") != digest
                    or result["runtime"] != baseline["runtime"]
                    or result.get("transport_ownership_verified") is not True
                    or result.get("mixed_thumbnail_contention_verified") is not True
                    or pressure.get("overlap_verified") is not True
                    or not pressure.get("ledger")
                ):
                    raise ValueError("Pressure worker did not verify the declared runtime and mixed workload")
                managed._run_process(output, "_verify", **process)
            verification = offline._read_json(output / "verification.json", managed.MAX_REPORT_BYTES)
            if (
                verification.get("specification_sha256") != digest
                or len(verification["results"]) != len(sources)
                or any(offline._source(Path(row["path"]), row["bound"]["sha256"]) != row["bound"] for row in sources)
            ):
                raise ValueError("Independent pressure product or retained-source verification failed")
            if any(
                managed._bound_file(Path(row["path"]), row["bound"]["sha256"], row["bound"]["size_bytes"]) != row["bound"]
                for row in authority["originals"]
            ):
                raise ValueError("Canonical original source changed during pressure measurement")
            peak = max(result["peak_rss_bytes"], observed["sampled_peak_rss_bytes"])
            margin = math.ceil(max(0, peak - result["baseline_rss_bytes"]) * 1.5)
            reasons = ["measured_margin_exceeds_native_profile"] if margin > 6 * offline.GIB else []
            report.update(
                status="not_qualified" if reasons else "measured",
                blocking_reasons=reasons,
                pressure=pressure,
                sampled=observed,
                measured_incremental_peak_plus_50_percent_bytes=margin,
                source_unchanged=True,
                independently_verified_revisions=len(verification["results"]),
            )
    except BaseException as error:
        report.update(status="failed", failure_type=type(error).__name__)
        offline._write_json(report_path, report, replace_owned_report=True)
        raise
    offline._write_json(report_path, report, replace_owned_report=True)
    return report


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] in {"_worker", "_verify"}:
        (_worker if sys.argv[1] == "_worker" else _verify)(Path(sys.argv[2]), sys.argv[3])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-profile-identity", required=True)
    parser.add_argument("--canonical-plan", type=Path, required=True)
    parser.add_argument("--canonical-bindings", type=Path, required=True)
    parser.add_argument("--s3-publication-root", type=Path, required=True)
    parser.add_argument("--s3-container", required=True)
    parser.add_argument("--history-per-state", type=int, required=True)
    parser.add_argument("--descriptor-regions", type=int, default=256)
    parser.add_argument("--submissions", type=int, default=5)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--process-timeout-seconds", type=int, default=300)
    report = qualify_pressure(**vars(parser.parse_args()))
    print(dumps_json({"schema": SCHEMA, "status": report["status"], "blocking_reasons": report["blocking_reasons"]}))
    return 0 if report["status"] in {"planned", "measured"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
