from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "dependency-review.yml"
DEPENDENCY_REVIEW_SHA = "bbc44d14a204704ccc493733616cd1e93a0321ec"


def _load_workflow(path: Path = WORKFLOW_PATH) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_dependency_review_workflow_exists() -> None:
    assert WORKFLOW_PATH.exists()


def test_dependency_review_workflow_triggers_on_pull_requests_to_main() -> None:
    workflow = _load_workflow()

    assert "pull_request" in workflow["on"]
    assert workflow["on"]["pull_request"]["branches"] == ["main"]


def test_dependency_review_workflow_is_advisory_and_sha_pinned() -> None:
    workflow = _load_workflow()
    job = workflow["jobs"]["dependency-review"]
    steps = job["steps"]
    dependency_review_step = next(
        step for step in steps if step.get("uses", "").startswith("actions/dependency-review-action@")
    )

    assert dependency_review_step["uses"] == f"actions/dependency-review-action@{DEPENDENCY_REVIEW_SHA}"
    assert dependency_review_step["with"]["warn-only"] == "true"
    assert dependency_review_step["with"]["retry-on-snapshot-warnings"] == "true"
    assert dependency_review_step["with"]["retry-on-snapshot-warnings-timeout"] == "120"
    assert workflow["permissions"]["contents"] == "read"


def test_review_compares_the_event_base_and_the_exact_commit_submission_checks_out() -> None:
    review = next(step for step in _load_workflow()["jobs"]["dependency-review"]["steps"] if step.get("id") == "review")
    submission = _load_workflow(WORKFLOW_PATH.with_name("dependency-submission.yml"))
    checkouts = [step for step in submission["jobs"]["submit-pypi"]["steps"] if step.get("id", "").startswith("checkout_")]

    assert review["with"]["base-ref"] == "${{ github.event.pull_request.base.sha }}"
    assert review["with"]["head-ref"] == "${{ github.sha }}"
    assert len(checkouts) == 2
    assert all(step["with"]["ref"] == review["with"]["head-ref"] for step in checkouts)


@pytest.mark.parametrize(
    ("outcome", "report_available", "snapshot_warnings", "error"),
    [
        ("success", "true", "false", None),
        ("success", "true", "true", "snapshot warnings after the indexing wait"),
        ("success", "false", "false", "did not return a complete dependency review report"),
        ("failure", "true", "false", "did not return a complete dependency review report"),
    ],
)
def test_review_reports_missing_evidence_as_incomplete(tmp_path, outcome, report_available, snapshot_warnings, error) -> None:
    steps = _load_workflow()["jobs"]["dependency-review"]["steps"]
    guard = next(step for step in steps if step["name"] == "Verify dependency review evidence")
    assert guard["if"] == "${{ !cancelled() }}"
    assert guard["env"]["REVIEW_OUTCOME"] == "${{ steps.review.outcome }}"
    assert "steps.review.outputs.dependency-changes != ''" in guard["env"]["REPORT_AVAILABLE"]
    assert "steps.review.outputs.comment-content != ''" in guard["env"]["REPORT_AVAILABLE"]
    assert "contains(steps.review.outputs.comment-content, '<h2>Snapshot Warnings</h2>')" in guard["env"]["SNAPSHOT_WARNINGS"]

    summary = tmp_path / "summary.md"
    base, target = "b" * 40, "a" * 40
    result = subprocess.run(
        ["bash", "-e", "-c", guard["run"]],
        env={
            **os.environ,
            "REVIEW_OUTCOME": outcome,
            "REPORT_AVAILABLE": report_available,
            "SNAPSHOT_WARNINGS": snapshot_warnings,
            "BASE_SHA": base,
            "TARGET_SHA": target,
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    report = summary.read_text(encoding="utf-8")
    assert base in report and target in report
    if error is None:
        assert result.returncode == 0
        assert "Reviewed dependency changes" in report
    else:
        assert result.returncode == 1
        assert "Dependency review incomplete" in report
        assert error in result.stdout
