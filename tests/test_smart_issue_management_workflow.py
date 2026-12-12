from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
SMART_TRIAGE_PATH = REPO_ROOT / ".github" / "workflows" / "smart-issue-management.yml"


def _workflow_text() -> str:
    return SMART_TRIAGE_PATH.read_text(encoding="utf-8")


def _load_workflow() -> dict:
    return yaml.load(_workflow_text(), Loader=yaml.BaseLoader)


def _run_triage_step() -> dict:
    workflow = _load_workflow()
    steps = workflow["jobs"]["smart-triage"]["steps"]
    return next(step for step in steps if step.get("name") == "Smart Issue Triage")


def test_smart_triage_workflow_remains_advisory_and_timeout_bounded() -> None:
    workflow = _load_workflow()
    job = workflow["jobs"]["smart-triage"]
    run_step = _run_triage_step()

    assert job["continue-on-error"] == "true"
    assert job["timeout-minutes"] == "10"
    assert run_step["timeout-minutes"] == "4"
    assert job["if"] == "vars.TP_ENABLE_AI_ADVISORIES == 'true'"
    assert "pull-requests" not in workflow["permissions"]
    summary = next(step for step in job["steps"] if step.get("name") == "AI Triage Status")
    assert summary["env"]["COMMENT_POSTED"] == "${{ steps.triage.outputs.comment_posted == 'true' }}"


def test_smart_triage_classifies_insufficient_quota_as_non_retryable() -> None:
    workflow = _workflow_text()

    assert "def get_openai_error(response):" in workflow
    assert 'non_retryable_429_codes = {"insufficient_quota"}' in workflow
    assert "if response.status_code == 429:" in workflow
    assert "OpenAI HTTP 429 non-retryable" in workflow


def test_smart_triage_preserves_transient_429_retry_behavior() -> None:
    workflow = _workflow_text()

    assert "OpenAI retryable 429" in workflow
    assert "base_wait = min(60, 2 ** attempt)" in workflow
    assert "jitter = random.uniform(0.5, 1.5)" in workflow
    assert "time.sleep(wait)" in workflow


def test_smart_triage_preserves_network_exception_retries() -> None:
    workflow = _workflow_text()

    assert "except requests.RequestException as e:" in workflow
    assert "OpenAI network error" in workflow
    assert "OpenAI request failed after retries" in workflow


def test_smart_triage_suppresses_fallback_pr_comments() -> None:
    workflow = _workflow_text()

    # Per AI_WORKFLOW_PATTERN.md, fallback AI-unavailable diagnostics stay in
    # logs and must not be posted as PR/issue comments. The previous
    # "## ⚠️ AI Triage Error" comment and its POST must both be gone.
    assert "AI Triage Error" not in workflow
    assert "error_comment" not in workflow
    assert "Fallback AI-unavailable diagnostics stay in logs only" in workflow


def test_smart_triage_triggers_only_on_new_or_reopened_issues() -> None:
    workflow = _load_workflow()
    triggers = workflow["on"]

    assert triggers == {"issues": {"types": ["opened", "reopened"]}}


@pytest.mark.parametrize("comment_status", [201, 403])
def test_opted_in_triage_reports_only_accepted_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comment_status: int
) -> None:
    issue_url = "https://api.github.com/repos/example/portal/issues/42"
    classification = {"category": "bug", "priority": "high", "labels": ["ci"], "summary": "Fix workflow."}
    github_get = Mock(return_value=SimpleNamespace(json=lambda: {"title": "Workflow fails", "body": "Traceback"}))
    post = Mock(
        side_effect=[
            SimpleNamespace(
                status_code=200,
                json=lambda: {"choices": [{"message": {"content": json.dumps(classification)}}]},
            ),
            SimpleNamespace(status_code=200),
            SimpleNamespace(status_code=comment_status),
        ]
    )
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(get=github_get, post=post))
    output = tmp_path / "github-output"
    output.touch()
    for key, value in {
        "OPENAI_API_KEY": "test",
        "GITHUB_TOKEN": "test",
        "ISSUE_NUMBER": "42",
        "REPO_FULL_NAME": "example/portal",
        "GITHUB_OUTPUT": str(output),
    }.items():
        monkeypatch.setenv(key, value)

    script = "\n".join(_run_triage_step()["run"].splitlines()[1:-1])
    exec(compile(script, "smart-issue-management.yml", "exec"), {})
    assert github_get.call_args.args == (issue_url,)
    model_call, label_call, comment_call = post.call_args_list
    assert model_call.kwargs["json"]["messages"][1]["content"].endswith("Classify this issue.")
    assert label_call.args == (f"{issue_url}/labels",)
    assert label_call.kwargs["json"] == {"labels": ["type: bug", "priority: high", "ci"]}
    assert comment_call.args == (f"{issue_url}/comments",)
    assert "Fix workflow." in comment_call.kwargs["json"]["body"]
    assert output.read_text(encoding="utf-8") == ("comment_posted=true\n" if comment_status == 201 else "")
