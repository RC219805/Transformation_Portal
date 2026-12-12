from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
AI_CODE_REVIEW_PATH = REPO_ROOT / ".github" / "workflows" / "ai-code-review.yml"


def _workflow_text() -> str:
    return AI_CODE_REVIEW_PATH.read_text(encoding="utf-8")


def _load_workflow() -> dict:
    return yaml.load(_workflow_text(), Loader=yaml.BaseLoader)


def _run_ai_code_review_step() -> dict:
    workflow = _load_workflow()
    steps = workflow["jobs"]["ai-review"]["steps"]
    return next(step for step in steps if step.get("name") == "Run AI Code Review")


def test_ai_code_review_workflow_remains_advisory_and_timeout_bounded() -> None:
    workflow = _load_workflow()
    job = workflow["jobs"]["ai-review"]
    run_step = _run_ai_code_review_step()

    assert job["continue-on-error"] == "true"
    assert job["timeout-minutes"] == "10"
    assert run_step["timeout-minutes"] == "4"
    assert "vars.TP_ENABLE_AI_ADVISORIES == 'true'" in job["if"]
    summary = next(step for step in job["steps"] if step.get("name") == "Summary")
    assert summary["env"]["COMMENT_POSTED"] == "${{ steps.review.outputs.comment_posted == 'true' }}"
    assert "if post_response.status_code == 201:" in run_step["run"]
    assert 'output.write("comment_posted=true\\n")' in run_step["run"]


@pytest.mark.parametrize("api_key", ["", "test-api-key"])
def test_ai_code_review_gates_preparation_on_available_api_key(tmp_path: Path, api_key: str) -> None:
    steps = _load_workflow()["jobs"]["ai-review"]["steps"]
    check = next(step for step in steps if step.get("name") == "Check API Key")
    output_file = tmp_path / "outputs.txt"
    result = subprocess.run(
        ["bash", "-c", check["run"]],
        env={**os.environ, "OPENAI_API_KEY": api_key, "GITHUB_OUTPUT": str(output_file)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output_file.read_text() == f"available={'true' if api_key else 'false'}\n"
    for name in ("Checkout", "Get changed files", "Set up Python", "Install dependencies", "Run AI Code Review"):
        step = next(step for step in steps if step.get("name") == name)
        assert "steps.api-key.outputs.available == 'true'" in step["if"]
    if api_key:
        assert api_key not in result.stdout + result.stderr


def test_ai_code_review_classifies_insufficient_quota_as_non_retryable() -> None:
    workflow = _workflow_text()

    assert "def get_openai_error(response):" in workflow
    assert 'non_retryable_429_codes = {"insufficient_quota"}' in workflow
    assert "if response.status_code == 429:" in workflow
    assert "OpenAI HTTP 429 non-retryable" in workflow


def test_ai_code_review_preserves_transient_429_retry_behavior() -> None:
    workflow = _workflow_text()

    assert "OpenAI retryable 429" in workflow
    assert "base_wait = min(60, 2 ** attempt)" in workflow
    assert "jitter = random.uniform(0.5, 1.5)" in workflow
    assert "time.sleep(wait)" in workflow


def test_ai_code_review_preserves_network_exception_retries() -> None:
    workflow = _workflow_text()

    assert "except requests.RequestException as e:" in workflow
    assert "OpenAI network error" in workflow
    assert "OpenAI request failed after retries" in workflow


def test_ai_code_review_suppresses_fallback_pr_comments() -> None:
    workflow = _workflow_text()

    assert "should_post_review_comment = False" in workflow
    assert "should_post_review_comment = bool(review_text)" in workflow
    assert "if should_post_review_comment and review_text:" in workflow
    assert "Post comments only when OpenAI returned real review content." in workflow
    assert "attempt even if fallback review_text used" not in workflow


@pytest.mark.parametrize(("model_status", "comment_status"), [(200, 201), (200, 403), (429, 201)])
def test_ai_code_review_records_only_an_accepted_comment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_status: int, comment_status: int
) -> None:
    delivery_attempts = []

    def post(url, **kwargs):
        if url.startswith("https://api.openai.com/"):
            payload = {"choices": [{"message": {"content": "Review text"}}]}
            if model_status == 429:
                payload = {"error": {"code": "insufficient_quota"}}
            return SimpleNamespace(status_code=model_status, text="", json=lambda: payload)
        delivery_attempts.append(kwargs["json"]["body"])
        return SimpleNamespace(status_code=comment_status)

    files = [{"filename": "workflow.py", "patch": "+print('hello')"}]
    response = SimpleNamespace(status_code=200, headers={}, json=lambda: files)
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(get=lambda *_args, **_kwargs: response, post=post))
    output = tmp_path / "github-output"
    output.touch()
    for key, value in {
        "OPENAI_API_KEY": "test",
        "GH_TOKEN": "test",
        "PR_NUMBER": "1",
        "REPO": "example/portal",
        "RESPONSE_FILE": str(tmp_path / "review"),
        "GITHUB_OUTPUT": str(output),
    }.items():
        monkeypatch.setenv(key, value)

    script = "\n".join(_run_ai_code_review_step()["run"].splitlines()[1:-1])
    exec(compile(script, "ai-code-review.yml", "exec"), {})
    assert len(delivery_attempts) == (1 if model_status == 200 else 0)
    assert output.read_text(encoding="utf-8") == (
        "comment_posted=true\n" if model_status == 200 and comment_status == 201 else ""
    )
