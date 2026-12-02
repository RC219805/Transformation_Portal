"""Contracts for the hosted APEX performance workflow."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from transformation_portal.core.security.model_lock import resolve_model_lock_revision

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "apex_performance.yml"
DA3_PYTHON = ".runtime/Depth-Anything-3/.venv-da3/bin/python"
MODEL_REPO = "depth-anything/DA3METRIC-LARGE"


def _load_workflow() -> dict:
    return yaml.load(WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


def _read_outputs(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines())


def _run_matrix_stage_check(
    tmp_path: Path,
    *,
    runner_outcomes: list[str | None],
    upload_outcomes: list[str | None],
    jobs_payload_override: str | None = None,
    gh_failure: bool = False,
) -> dict[str, str]:
    workflow = _load_workflow()
    script = _step(workflow["jobs"]["apex_gate"], "Resolve Matrix Stage Outcomes")["run"]
    jobs = [
        {
            "name": f"Run (v{index} / local)",
            "steps": [
                {"name": "Run APEX Matrix", "conclusion": runner_outcome},
                {"name": "Upload Results", "conclusion": upload_outcome},
            ],
        }
        for index, (runner_outcome, upload_outcome) in enumerate(zip(runner_outcomes, upload_outcomes, strict=True), start=1)
    ]
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(
        jobs_payload_override if jobs_payload_override is not None else json.dumps({"jobs": jobs}),
        encoding="utf-8",
    )
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    fake_gh = fakebin / "gh"
    fake_gh.write_text(
        '#!/bin/sh\n[ "$FAKE_GH_FAIL" != "1" ] || exit 1\ncat "$FAKE_GH_JOBS"\n',
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)

    output_path = tmp_path / "stage-output.txt"
    env = os.environ.copy()
    env.update(
        {
            "EXPECTED_MATRIX_JOBS": "2",
            "FAKE_GH_FAIL": "1" if gh_failure else "0",
            "FAKE_GH_JOBS": str(jobs_path),
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_REPOSITORY": "example/repo",
            "GITHUB_RUN_ID": "123",
            "PATH": f"{fakebin}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{env['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
        }
    )
    completed = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    return _read_outputs(output_path)


def _run_results_check(
    tmp_path: Path,
    *,
    runner_outcome: str,
    upload_outcome: str,
    download_outcome: str,
    result_names: list[str],
    matrix_result: str = "success",
    qualification: bool = False,
    expected_exit: int = 0,
    expected_diagnostic: str | None = None,
) -> dict[str, str]:
    workflow = _load_workflow()
    script = _step(workflow["jobs"]["apex_gate"], "Check downloaded results")["run"]
    results_dir = tmp_path / "apex_downloaded_results"
    results_dir.mkdir(exist_ok=True)
    for result_name in result_names:
        (results_dir / result_name).write_text("{}\n", encoding="utf-8")

    output_path = tmp_path / "github-output.txt"
    env = os.environ.copy()
    env.update(
        {
            "DOWNLOAD_OUTCOME": download_outcome,
            "GITHUB_OUTPUT": str(output_path),
            "MATRIX_RESULT": matrix_result,
            "RUNNER_OUTCOME": runner_outcome,
            "UPLOAD_OUTCOME": upload_outcome,
            "APEX_QUALIFICATION": str(qualification).lower(),
            "APEX_RUN_ID": "123-1",
            "APEX_COMMIT_SHA": "a" * 40,
            "PYTHONPATH": f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}",
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}",
        }
    )
    completed = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == expected_exit, (completed.stdout, completed.stderr)
    if expected_diagnostic is not None:
        assert expected_diagnostic in completed.stdout, completed.stdout
    return _read_outputs(output_path)


def _run_partial_report(
    tmp_path: Path,
    *,
    runner_outcome: str,
    upload_outcome: str,
    download_outcome: str,
) -> str:
    workflow = _load_workflow()
    script = _step(workflow["jobs"]["apex_gate"], "Generate PR Comment")["run"]
    script = script.replace("${{ steps.results_check.outputs.evidence_complete }}", "false", 1)
    env = os.environ.copy()
    env.update(
        {
            "DOWNLOAD_OUTCOME": download_outcome,
            "MATRIX_RESULT": "failure",
            "RUNNER_OUTCOME": runner_outcome,
            "UPLOAD_OUTCOME": upload_outcome,
        }
    )
    completed = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    return (tmp_path / "apex_comment.md").read_text(encoding="utf-8")


def test_real_da3_lane_bootstraps_only_the_governed_isolated_runtime() -> None:
    workflow = _load_workflow()
    matrix_job = workflow["jobs"]["apex_matrix"]
    install_step = _step(matrix_job, "Install dependencies (ML tier)")
    run_step = _step(matrix_job, "Run APEX Matrix")
    install_script = install_step["run"]

    assert install_step["if"] == "github.event.inputs.mode == 'real' || github.event_name == 'schedule'"
    assert matrix_job["steps"].index(install_step) < matrix_job["steps"].index(run_step)
    assert "./scripts/setup/install_da3_runtime.sh --profile baseline" in install_script
    assert DA3_PYTHON in install_script
    assert "TRANSFORMATION_PORTAL_DA3_PYTHON" in install_script
    assert "TP_STRICT_MODEL_LOCK=1" in install_script
    assert 'if [[ "${BACKEND_ID}" == "da3" ]]' in install_script
    assert 'python -m pip install -e ".[ml]"' in install_script


def test_dispatch_inputs_are_passed_as_environment_data() -> None:
    workflow = _load_workflow()
    matrix = workflow["jobs"]["apex_matrix"]
    run_step = _step(matrix, "Run APEX Matrix")

    assert set(run_step["env"]) >= {"MODE", "BACKEND_ID", "SAMPLE_SIZE", "DEVICE", "APEX_QUALIFICATION"}
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            assert "${{ github.event.inputs." not in step.get("run", "")


def _render_matrix_run_script() -> str:
    workflow = _load_workflow()
    script = _step(workflow["jobs"]["apex_matrix"], "Run APEX Matrix")["run"]
    expressions = {
        "github.event_name": "workflow_dispatch",
        "env.APEX_RUN_ID": "123",
        "env.APEX_COMMIT_SHA": "a" * 40,
        "matrix.workflow_version": "v1",
        "matrix.zone": "local",
        "env.APEX_RESULTS_DIR": "results",
        "env.APEX_LEDGER_DB": "ledger.db",
    }
    for expression, value in expressions.items():
        script = script.replace("${{ " + expression + " }}", value)
    return script


def test_matrix_dispatch_preserves_shell_metacharacters_as_literal_arguments(tmp_path: Path) -> None:
    script = _render_matrix_run_script()
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    fake_python = fakebin / "python"
    fake_python.write_text('#!/bin/sh\nprintf "%s\\0" "$@" > "$CAPTURE"\n', encoding="utf-8")
    fake_python.chmod(0o755)
    capture = tmp_path / "args"
    malicious_value = '$(touch injected); "quoted" `touch injected`'
    env = {
        **os.environ,
        "PATH": f"{fakebin}{os.pathsep}{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "MODE": "real",
        "BACKEND_ID": malicious_value,
        "SAMPLE_SIZE": malicious_value,
        "DEVICE": malicious_value,
    }
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "injected").exists()
    arguments = capture.read_text().split("\0")
    for flag in ("--backend-id", "--sample-size", "--device"):
        assert arguments[arguments.index(flag) + 1] == malicious_value


def test_qualification_inputs_checked_before_runtime_install(tmp_path: Path) -> None:
    workflow = _load_workflow()
    matrix = workflow["jobs"]["apex_matrix"]
    validator = _step(matrix, "Validate qualification inputs")
    assert workflow["on"]["workflow_dispatch"]["inputs"]["qualification"]["default"] == "false"
    assert matrix["runs-on"] == "ubuntu-latest"
    assert validator["if"] == "inputs.qualification"
    assert matrix["steps"].index(validator) < matrix["steps"].index(_step(matrix, "Install dependencies (ML tier)"))

    env = {**os.environ, "MODE": "real", "BACKEND_ID": "da3", "DEVICE": "cpu", "SAMPLE_SIZE": "20"}
    rejected = subprocess.run(["bash", "-c", validator["run"]], cwd=tmp_path, env=env, capture_output=True, check=False)
    assert rejected.returncode == 1
    assert b"three images per batch" in rejected.stdout
    env["SAMPLE_SIZE"] = "3"
    accepted = subprocess.run(["bash", "-c", validator["run"]], cwd=tmp_path, env=env, capture_output=True, check=False)
    assert accepted.returncode == 0


def test_qualification_runs_twenty_separate_offline_batch_invocations(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "if sys.argv[1] == '-c':\n"
        "    print('0' * 40)\n"
        "else:\n"
        "    with open(os.environ['CAPTURE'], 'a', encoding='utf-8') as capture:\n"
        "        capture.write(json.dumps([os.environ['HF_HUB_OFFLINE'], sys.argv[1:]]) + '\\n')\n",
        encoding="utf-8",
    )
    fake_lscpu = bin_dir / "lscpu"
    fake_lscpu.write_text("#!/bin/sh\necho 'Architecture: x86_64'\n", encoding="utf-8")
    venv = tmp_path / "da3-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / ".tp-da3-runtime-authority.json").write_text("{}", encoding="utf-8")
    fake_da3 = venv / "bin" / "python"
    fake_da3.write_text(
        '#!/bin/sh\nif [ "$1" = "-" ]; then test "$2" = "depth-anything/DA3METRIC-LARGE"; ' "else printf '%s\\n' '[]'; fi\n",
        encoding="utf-8",
    )
    for executable in (fake_python, fake_lscpu, fake_da3):
        executable.chmod(0o755)
    capture = tmp_path / "invocations.jsonl"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "MODE": "real",
        "BACKEND_ID": "da3",
        "SAMPLE_SIZE": "3",
        "DEVICE": "cpu",
        "APEX_QUALIFICATION": "true",
        "TRANSFORMATION_PORTAL_DA3_PYTHON": str(fake_da3),
    }
    result = subprocess.run(
        ["bash", "-c", _render_matrix_run_script()], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    invocations = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    assert len(invocations) == 20
    for index, (offline, argv) in enumerate(invocations, start=1):
        assert offline == "1"
        assert argv[0] == "scripts/apex_matrix_runner.py"
        assert argv[argv.index("--sample-size") + 1] == "3"
        assert argv[argv.index("--output-dir") + 1] == f"results/qualification/v1/batch-{index:02d}"
    assert (tmp_path / "results" / "qualification" / "v1" / "runtime-authority.json").is_file()


@pytest.fixture
def qualification_results(tmp_path: Path) -> Path:
    root = tmp_path / "apex_downloaded_results"
    governance = json.loads((REPO_ROOT / "config" / "da3_runtime_identity_contract.json").read_text(encoding="utf-8"))
    fixture_dir = REPO_ROOT / "tests" / "fixtures" / "apex_images"
    revision = resolve_model_lock_revision(MODEL_REPO, None, strict=True)
    for recipe in ("v1", "v2"):
        directory = root / "qualification" / recipe
        directory.mkdir(parents=True)
        (directory / "runner.txt").write_text("runner_label=ubuntu-latest\nhf_hub_offline=1\n", encoding="utf-8")
        (directory / "model-lock.txt").write_text(f"{MODEL_REPO} {revision}\n", encoding="utf-8")
        (directory / "runtime-packages.json").write_text('[{"name":"torch","version":"2.13.0"}]', encoding="utf-8")
        (directory / "runtime-authority.json").write_text(
            json.dumps(
                {
                    "schema": "tp.da3.runtime-authority.v1",
                    "platform_system": "Linux",
                    "profile": "baseline",
                    "python_version": "3.11",
                    "cache_authority_enabled": False,
                    "dependency_lock_sha256": governance["dependency_lock_sha256"],
                    "source_revision": governance["source_revision"],
                }
            ),
            encoding="utf-8",
        )
        for index in range(1, 21):
            batch = directory / f"batch-{index:02d}"
            batch.mkdir()
            observation = {
                "run_spec": {
                    "run_id": "123-1",
                    "commit_sha": "a" * 40,
                    "workflow_version": recipe,
                    "zones": ["local"],
                    "device": "cpu",
                    "backend_id": "da3",
                },
                "zone": "local",
                "phase_timings": {"authoritative_batch_total": 28.0},
                "resource_metadata": {"recipe_sha256": "b" * 64},
                "capsules": [
                    {
                        "image_id": source.stem,
                        "image_path": source.name,
                        "input_hash": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
                        "original_shape": [512, 512],
                        "enforced_shape": [504, 504],
                        "pixel_count": 504**2,
                        "dimension_adjustment": "cropped",
                        "backend_id": "da3",
                        "model_variant": "da3-metric",
                        "device": "cpu",
                        "timings": {"total": 28.0},
                        "config_hash": "b" * 64,
                        "pipeline_version": "0.8.0",
                        "workflow_version": recipe,
                        "zone": "local",
                        "schema_version": "2.1.0",
                        "measurement_id": f"{recipe}-{index}",
                        "measurement_unit": "batch_wall_seconds",
                        "workload_id": ("c" if recipe == "v1" else "d") * 64,
                    }
                    for source in sorted(fixture_dir.glob("apex_test_*.jpg"))
                ],
            }
            (batch / f"observation_{recipe}_local.json").write_text(json.dumps(observation), encoding="utf-8")
    return root


def test_qualification_gate_checks_complete_vectors_and_rebuilds_all_capsules(
    tmp_path: Path, qualification_results: Path
) -> None:
    evidence = _run_results_check(
        tmp_path,
        runner_outcome="success",
        upload_outcome="success",
        download_outcome="success",
        result_names=[],
        qualification=True,
    )
    assert evidence["evidence_complete"] == "true"
    report = json.loads((tmp_path / "apex-qualification.json").read_text(encoding="utf-8"))
    assert report["budget_status"] == "unbound"
    for recipe, digest in (("v1", "c"), ("v2", "d")):
        assert report["recipes"][recipe]["independent_count"] == 20
        assert report["recipes"][recipe]["workload_id"] == digest * 64
    assert len(report["fixture_sha256"]) == 3

    ledger = tmp_path / "qualification.db"
    rebuilt = subprocess.run(
        [
            sys.executable,
            "scripts/apex_rebuild_ledger.py",
            "--input-dir",
            str(qualification_results),
            "--ledger-db",
            str(ledger),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        check=False,
        capture_output=True,
        text=True,
    )
    assert rebuilt.returncode == 0, (rebuilt.stdout, rebuilt.stderr)
    with sqlite3.connect(ledger) as connection:
        assert connection.execute("SELECT COUNT(*) FROM performance_capsules").fetchone() == (120,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("measurement_id", "v1-19", "observed 19"),
        ("workload_id", "e" * 64, "incompatible_workload_or_context"),
        ("is_synthetic", True, "incompatible capsule"),
        ("input_hash", "0" * 16, "checked-in qualification fixtures"),
    ],
)
def test_qualification_rejects_incompatible_or_reused_batches(
    qualification_results: Path, field: str, value: str | bool, message: str
) -> None:
    path = qualification_results / "qualification" / "v1" / "batch-20" / "observation_v1_local.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for capsule in payload["capsules"]:
        capsule[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path = qualification_results.parent
    evidence = _run_results_check(
        tmp_path,
        runner_outcome="success",
        upload_outcome="success",
        download_outcome="success",
        result_names=[],
        qualification=True,
        expected_exit=1,
        expected_diagnostic=message,
    )
    assert evidence["evidence_complete"] == "false"
    assert not (tmp_path / "apex-qualification.json").exists()


def test_qualification_gate_refuses_partial_artifacts(tmp_path: Path) -> None:
    outputs = _run_results_check(
        tmp_path,
        runner_outcome="success",
        upload_outcome="success",
        download_outcome="success",
        result_names=["observation_v1_local.json", "observation_v2_local.json"],
        qualification=True,
        expected_exit=1,
    )
    assert outputs["evidence_complete"] == "false"
    assert not (tmp_path / "apex-qualification.json").exists()


def test_gate_exposes_each_transfer_stage_and_fail_closed_publishers() -> None:
    workflow = _load_workflow()
    matrix_job = workflow["jobs"]["apex_matrix"]
    gate_job = workflow["jobs"]["apex_gate"]
    stage_script = _step(gate_job, "Resolve Matrix Stage Outcomes")["run"]
    results_script = _step(gate_job, "Check downloaded results")["run"]
    report_script = _step(gate_job, "Generate PR Comment")["run"]
    ledger_upload = _step(gate_job, "Upload Ledger Artifact")

    assert _step(matrix_job, "Run APEX Matrix")["id"] == "run_apex"
    assert _step(matrix_job, "Upload Results")["id"] == "upload_results"
    assert _step(matrix_job, "Upload Results")["with"]["if-no-files-found"] == "error"
    assert gate_job["permissions"]["actions"] == "read"
    assert "actions/runs/${GITHUB_RUN_ID}/jobs?per_page=100" in stage_script
    assert "aggregate_step('Run APEX Matrix')" in stage_script
    assert "aggregate_step('Upload Results')" in stage_script
    assert "observation_v1_local.json observation_v2_local.json" in results_script
    assert '"${RUNNER_OUTCOME}" == "success"' in results_script
    assert '"${UPLOAD_OUTCOME}" == "success"' in results_script
    assert '"${DOWNLOAD_OUTCOME}" == "success"' in results_script
    assert "evidence_complete=true" in results_script
    assert "The `Run APEX Matrix` stage did not complete successfully" in report_script
    assert "The current-run matrix runner outcome could not be resolved" in report_script
    assert "APEX result upload failed after successful matrix execution" in report_script
    assert "The current-run result upload outcome could not be resolved" in report_script
    assert "APEX result download failed after successful matrix execution and upload" in report_script
    assert "The current-run result download outcome could not be resolved" in report_script
    assert "Complete V1/V2 APEX evidence was not present after successful transfer" in report_script
    assert gate_job["outputs"]["evidence_complete"] == "${{ steps.results_check.outputs.evidence_complete }}"
    assert gate_job["outputs"]["runner_outcome"] == "${{ steps.matrix_stages.outputs.runner_outcome }}"
    assert gate_job["outputs"]["upload_outcome"] == "${{ steps.matrix_stages.outputs.upload_outcome }}"
    assert gate_job["outputs"]["download_outcome"] == "${{ steps.results_check.outputs.download_outcome }}"
    assert "steps.results_check.outputs.evidence_complete == 'true'" in ledger_upload["if"]
    assert "steps.rebuild_ledger.outcome == 'success'" in ledger_upload["if"]
    assert "steps.aggregate_stats.outcome == 'success'" in ledger_upload["if"]
    assert ledger_upload["with"]["name"] == (
        "apex-ledger${{ inputs.qualification && format('-{0}', github.run_attempt) || '' }}"
    )


@pytest.mark.parametrize(
    ("runner_outcomes", "upload_outcomes", "expected_runner", "expected_upload"),
    [
        (["failure", "success"], ["success", "success"], "failure", "success"),
        (["success", "success"], ["failure", "success"], "success", "failure"),
        (["success", "success"], ["success", "success"], "success", "success"),
    ],
)
def test_gate_resolves_stage_outcomes_across_every_matrix_leg(
    tmp_path: Path,
    runner_outcomes: list[str],
    upload_outcomes: list[str],
    expected_runner: str,
    expected_upload: str,
) -> None:
    outputs = _run_matrix_stage_check(
        tmp_path,
        runner_outcomes=runner_outcomes,
        upload_outcomes=upload_outcomes,
    )

    assert outputs["runner_outcome"] == expected_runner
    assert outputs["upload_outcome"] == expected_upload
    assert outputs["matrix_job_count"] == "2"


def test_gate_stage_lookup_is_unknown_when_a_matrix_leg_is_missing(tmp_path: Path) -> None:
    outputs = _run_matrix_stage_check(
        tmp_path,
        runner_outcomes=["success"],
        upload_outcomes=["success"],
    )

    assert outputs["runner_outcome"] == "unknown"
    assert outputs["upload_outcome"] == "unknown"


def test_gate_stage_lookup_is_unknown_when_step_conclusion_is_missing(tmp_path: Path) -> None:
    outputs = _run_matrix_stage_check(
        tmp_path,
        runner_outcomes=["success", "success"],
        upload_outcomes=["success", None],
    )

    assert outputs["runner_outcome"] == "success"
    assert outputs["upload_outcome"] == "unknown"


@pytest.mark.parametrize(
    ("jobs_payload_override", "gh_failure"),
    [
        pytest.param(None, True, id="jobs-api-failure"),
        pytest.param("{malformed", False, id="malformed-jobs-json"),
    ],
)
def test_gate_stage_lookup_fails_closed_when_job_evidence_is_unavailable(
    tmp_path: Path,
    jobs_payload_override: str | None,
    gh_failure: bool,
) -> None:
    outputs = _run_matrix_stage_check(
        tmp_path,
        runner_outcomes=["success", "success"],
        upload_outcomes=["success", "success"],
        jobs_payload_override=jobs_payload_override,
        gh_failure=gh_failure,
    )

    assert outputs["runner_outcome"] == "unknown"
    assert outputs["upload_outcome"] == "unknown"


@pytest.mark.parametrize(
    ("runner_outcome", "upload_outcome", "download_outcome", "result_names", "expected_complete"),
    [
        ("failure", "success", "success", ["observation_v1_local.json", "observation_v2_local.json"], "false"),
        ("success", "failure", "success", ["observation_v1_local.json", "observation_v2_local.json"], "false"),
        ("success", "success", "failure", ["observation_v1_local.json", "observation_v2_local.json"], "false"),
        ("success", "success", "success", ["observation_v1_local.json"], "false"),
        ("success", "success", "success", ["observation_v1_local.json", "observation_v2_local.json"], "true"),
    ],
)
def test_gate_requires_successful_complete_v1_v2_evidence(
    tmp_path: Path,
    runner_outcome: str,
    upload_outcome: str,
    download_outcome: str,
    result_names: list[str],
    expected_complete: str,
) -> None:
    outputs = _run_results_check(
        tmp_path,
        runner_outcome=runner_outcome,
        upload_outcome=upload_outcome,
        download_outcome=download_outcome,
        result_names=result_names,
    )

    assert outputs["evidence_complete"] == expected_complete


@pytest.mark.parametrize(
    ("runner_outcome", "upload_outcome", "download_outcome", "expected_message"),
    [
        ("failure", "success", "success", "The `Run APEX Matrix` stage did not complete successfully"),
        ("unknown", "unknown", "success", "The current-run matrix runner outcome could not be resolved"),
        ("success", "failure", "success", "APEX result upload failed after successful matrix execution"),
        ("success", "unknown", "success", "The current-run result upload outcome could not be resolved"),
        ("success", "success", "failure", "APEX result download failed after successful matrix execution and upload"),
        ("success", "success", "unknown", "The current-run result download outcome could not be resolved"),
        ("success", "success", "success", "Complete V1/V2 APEX evidence was not present after successful transfer"),
    ],
)
def test_partial_report_names_the_failed_stage(
    tmp_path: Path,
    runner_outcome: str,
    upload_outcome: str,
    download_outcome: str,
    expected_message: str,
) -> None:
    report = _run_partial_report(
        tmp_path,
        runner_outcome=runner_outcome,
        upload_outcome=upload_outcome,
        download_outcome=download_outcome,
    )

    assert expected_message in report


def test_real_evidence_consumers_require_current_run_results() -> None:
    workflow = _load_workflow()
    dashboard_job = workflow["jobs"]["dashboard_deploy"]
    backup_job = workflow["jobs"]["weekly_backup"]
    download_step = _step(backup_job, "Download Current Run Ledger")

    assert dashboard_job["needs"] == "apex_gate"
    assert "needs.apex_gate.outputs.evidence_complete == 'true'" in dashboard_job["if"]
    assert "github.event_name == 'schedule'" in dashboard_job["if"]
    assert "github.event.inputs.mode == 'real'" in dashboard_job["if"]

    assert backup_job["needs"] == "apex_gate"
    assert backup_job["if"] == "github.event_name == 'schedule' && needs.apex_gate.outputs.evidence_complete == 'true'"
    assert download_step["uses"].startswith("actions/download-artifact@")
    assert download_step["with"] == {"name": "apex-ledger"}
    assert "dawidd6/action-download-artifact" not in WORKFLOW_PATH.read_text(encoding="utf-8")
