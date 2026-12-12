"""Regression tests for ``scripts/ci/track_test_flakes.py`` and ``scripts/ci/analyze_flakes.py``.

Both CLIs document a ``--ledger`` flag; it must select the ledger that is
read and written instead of silently falling back to ``tests/flake_ledger.json``.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.regression]

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK = REPO_ROOT / "scripts" / "ci" / "track_test_flakes.py"
ANALYZE = REPO_ROOT / "scripts" / "ci" / "analyze_flakes.py"
DEFAULT_LEDGER = REPO_ROOT / "tests" / "flake_ledger.json"
FIREWALL = REPO_ROOT / ".github" / "workflows" / "ci-quality-firewall.yml"


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=60, check=False)


def _track_workflow_reports(
    tmp_path: Path, *, core_result: str = "success", ml_result: str = "skipped"
) -> subprocess.CompletedProcess[str]:
    job = yaml.safe_load(FIREWALL.read_text(encoding="utf-8"))["jobs"]["flake-analysis"]
    step = next(step for step in job["steps"] if step.get("name") == "Track flakes")
    assert step["env"] == {
        "TP_FLAKE_CORE_RESULT": "${{ needs.test-core.result }}",
        "TP_FLAKE_ML_RESULT": "${{ needs.test-ml.result }}",
    }
    # Use a standalone copy so the compatibility wrapper resolves its ledger inside tmp_path.
    (tmp_path / "scripts" / "ci").mkdir(parents=True)
    for script_path in (TRACK, REPO_ROOT / "scripts" / "track_test_flakes.py", REPO_ROOT / "scripts" / "__init__.py"):
        shutil.copy2(script_path, tmp_path / script_path.relative_to(REPO_ROOT))
    python = f'python() {{ {shlex.quote(sys.executable)} "$@"; }}\n'
    return subprocess.run(
        ["bash", "-e", "-c", python + step["run"]],
        cwd=tmp_path,
        env={**os.environ, "TP_FLAKE_CORE_RESULT": core_result, "TP_FLAKE_ML_RESULT": ml_result},
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


def test_track_writes_the_ledger_named_by_flag_and_leaves_default_untouched(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps({"tests": [{"nodeid": "tests/test_x.py::test_a", "outcome": "failed", "call": {"duration": 0.1}}]}),
        encoding="utf-8",
    )
    custom = tmp_path / "nested" / "custom_ledger.json"
    default_before = DEFAULT_LEDGER.read_bytes() if DEFAULT_LEDGER.exists() else None

    proc = _run([str(TRACK), str(report), "--ledger", str(custom), "--quiet"])

    assert proc.returncode == 0, proc.stderr
    assert custom.exists()
    ledger = json.loads(custom.read_text(encoding="utf-8"))
    assert ledger["tests"]["tests/test_x.py::test_a"]["total_runs"] == 1
    default_after = DEFAULT_LEDGER.read_bytes() if DEFAULT_LEDGER.exists() else None
    assert default_after == default_before

    # A second run must accumulate into the same custom ledger.
    proc = _run([str(TRACK), str(report), "--ledger", str(custom), "--quiet"])
    assert proc.returncode == 0, proc.stderr
    ledger = json.loads(custom.read_text(encoding="utf-8"))
    assert ledger["tests"]["tests/test_x.py::test_a"]["total_runs"] == 2


def test_analyze_reads_the_ledger_named_by_flag(tmp_path: Path) -> None:
    custom = tmp_path / "custom_ledger.json"
    custom.write_text(
        json.dumps(
            {
                "config": {},
                "tests": {
                    "t": {
                        "status": "quarantined",
                        "total_runs": 10,
                        "flake_count": 5,
                        "flake_rate": 0.5,
                        "test_id": "t",
                        "last_outcome": "failed",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    proc = _run([str(ANALYZE), "--format", "json", "--ledger", str(custom)])

    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["total_tests"] == 1
    assert stats["quarantined"] == 1
    assert stats["total_runs"] == 10


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        ('{"tests": [', "Malformed JSON"),
        ('{"tests": []}', "expected a nonempty tests array"),
        ('{"tests": {}}', "expected a nonempty tests array"),
        ('{"tests": [{"nodeid": "", "outcome": "passed"}]}', "needs a nodeid and a valid pytest outcome"),
        ('{"tests": [{"nodeid": "test_example.py::test_a", "outcome": "skipped"}]}', "no passed or failed test outcomes"),
    ],
    ids=("malformed", "empty", "wrong-inventory-type", "invalid-test-record", "only-skips"),
)
def test_firewall_rejects_unusable_reports_without_publishing_partial_history(
    tmp_path: Path, content: str, diagnostic: str
) -> None:
    results = tmp_path / "test-results"
    results.mkdir()
    good_report = results / "core-py3.11.json"
    good_report.write_text('{"tests": [{"nodeid": "test_example.py::test_a", "outcome": "passed"}]}', encoding="utf-8")
    ledger = tmp_path / "tests" / "flake_ledger.json"
    populated = _run([str(TRACK), str(good_report), "--ledger", str(ledger), "--quiet"])
    assert populated.returncode == 0, populated.stderr
    before = ledger.read_bytes()
    report = results / "core-py3.12.json"
    report.write_text(content, encoding="utf-8")

    result = _track_workflow_reports(tmp_path)

    assert result.returncode != 0
    assert "Processing test-results/core-py3.11.json..." in result.stdout
    assert "test-results/core-py3.12.json" in result.stderr
    assert diagnostic in result.stderr
    assert ledger.read_bytes() == before


def test_standalone_tracker_accepts_legacy_empty_reports(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text('{"tests": []}', encoding="utf-8")
    ledger = tmp_path / "ledger.json"

    result = _run([str(TRACK), str(report), "--ledger", str(ledger), "--quiet"])

    assert result.returncode == 0, result.stderr
    assert json.loads(ledger.read_text(encoding="utf-8"))["tests"] == {}


@pytest.mark.parametrize("missing_report", ["core-py3.11.json", "core-py3.12.json", "ml-py3.11.json"])
def test_firewall_requires_artifacts_from_each_successful_test_lane(tmp_path: Path, missing_report: str) -> None:
    results = tmp_path / "test-results"
    results.mkdir()
    for report in ("core-py3.11.json", "core-py3.12.json", "ml-py3.11.json"):
        if report != missing_report:
            (results / report).write_text('{"tests": [{"nodeid": "test_a", "outcome": "passed"}]}', encoding="utf-8")

    result = _track_workflow_reports(tmp_path, ml_result="success")

    assert result.returncode != 0
    assert f"Missing pytest JSON report for a successful test job: test-results/{missing_report}" in result.stdout
    assert not (tmp_path / "tests" / "flake_ledger.json").exists()


def test_firewall_accepts_ml_report_when_core_was_skipped(tmp_path: Path) -> None:
    results = tmp_path / "test-results"
    results.mkdir()
    (results / "ml-py3.11.json").write_text('{"tests": [{"nodeid": "test_a", "outcome": "passed"}]}', encoding="utf-8")

    result = _track_workflow_reports(tmp_path, core_result="skipped", ml_result="success")

    assert result.returncode == 0, result.stderr
    ledger = json.loads((tmp_path / "tests" / "flake_ledger.json").read_text(encoding="utf-8"))
    assert ledger["tests"]["test_a"]["total_runs"] == 1


def test_firewall_restores_the_previous_runs_ledger_before_tracking(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("GitHub Script contract needs Node.js")
    job = yaml.safe_load(FIREWALL.read_text(encoding="utf-8"))["jobs"]["flake-analysis"]
    steps = {step["name"]: step for step in job["steps"] if "name" in step}
    lookup = steps["Locate previous flake ledger artifact on main"]["with"]["script"]
    lookup_driver = (
        """
const assert = require("node:assert/strict");
const calls = [];
const outputs = {};
// Replay run 20 after the newer run 30 has already succeeded.
const context = {runId: 4, runNumber: 20, runAttempt: 2, repo: {owner: "example", repo: "portal"}};
const core = {info() {}, setOutput(key, value) { outputs[key] = value; }};
const actions = {
  listWorkflowRuns() {},
  listWorkflowRunArtifacts({run_id}) {
    calls.push(run_id);
    return {data: {artifacts: [{name: "flake-ledger", expired: run_id === 3}]}};
  }
};
const github = {rest: {actions}, paginate: {
  async *iterator(method, args) {
    assert.equal(method, actions.listWorkflowRuns);
    assert.equal(args.branch, "main");
    assert.equal(args.status, "success");
    assert.equal(args.event, "workflow_run");
    yield {data: [
      {id: 5, run_number: 30, conclusion: "success"},
      {id: 4, run_number: 20, conclusion: "success"},
      {id: 3, run_number: 19, conclusion: "success"},
    ]};
    yield {data: [
      {id: 6, run_number: 18, conclusion: "failure"},
      {id: 2, run_number: 10, conclusion: "success"},
    ]};
    throw new Error("lookup continued after finding a ledger");
  }
}};
(async () => {
"""
        + lookup
        + """
})().then(() => {
  assert.deepEqual(calls, [3, 2]);
  assert.deepEqual(outputs, {found: "true", run_id: "2"});
}).catch((error) => { console.error(error); process.exitCode = 1; });
"""
    )
    result = subprocess.run([node, "-e", lookup_driver], capture_output=True, text=True, check=False, timeout=15)
    assert result.returncode == 0, result.stderr
    assert steps["Download previous flake ledger"]["with"]["run-id"] == "${{ steps.find-ledger.outputs.run_id }}"

    report = tmp_path / "report.json"
    test_id = "tests/test_x.py::test_a"
    report.write_text(json.dumps({"tests": [{"nodeid": test_id, "outcome": "passed"}]}), encoding="utf-8")
    previous = tmp_path / "previous-ledger" / "flake_ledger.json"
    first_run = _run([str(TRACK), str(report), "--ledger", str(previous)])
    assert first_run.returncode == 0, first_run.stderr

    restore = steps["Restore previous flake ledger"]["run"]
    restored = subprocess.run(["bash", "-e", "-c", restore], cwd=tmp_path, capture_output=True, check=False, timeout=15)
    assert restored.returncode == 0, restored.stderr
    ledger = tmp_path / "tests" / "flake_ledger.json"
    results = tmp_path / "test-results"
    results.mkdir()
    shutil.copy2(report, results / "core-py3.11.json")
    shutil.copy2(report, results / "core-py3.12.json")
    second_run = _track_workflow_reports(tmp_path)
    assert second_run.returncode == 0, second_run.stderr
    assert json.loads(ledger.read_text(encoding="utf-8"))["tests"][test_id]["total_runs"] == 3

    previous.unlink()
    missing = subprocess.run(["bash", "-e", "-c", restore], cwd=tmp_path, capture_output=True, check=False, timeout=15)
    assert missing.returncode != 0
