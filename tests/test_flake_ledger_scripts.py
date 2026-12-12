"""Regression tests for ``scripts/ci/track_test_flakes.py`` and ``scripts/ci/analyze_flakes.py``.

Both CLIs document a ``--ledger`` flag; it must select the ledger that is
read and written instead of silently falling back to ``tests/flake_ledger.json``.
"""

from __future__ import annotations

import json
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
const context = {runId: 4, repo: {owner: "example", repo: "portal"}};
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
    yield {data: [{id: 4, conclusion: "success"}, {id: 3, conclusion: "success"}]};
    yield {data: [{id: 2, conclusion: "success"}]};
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
    second_run = _run([str(TRACK), str(report), "--ledger", str(ledger)])
    assert second_run.returncode == 0, second_run.stderr
    assert json.loads(ledger.read_text(encoding="utf-8"))["tests"][test_id]["total_runs"] == 2

    previous.unlink()
    missing = subprocess.run(["bash", "-e", "-c", restore], cwd=tmp_path, capture_output=True, check=False, timeout=15)
    assert missing.returncode != 0
