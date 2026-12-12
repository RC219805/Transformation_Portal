from __future__ import annotations

import importlib.util
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = PROJECT_ROOT / "scripts" / "validate_ci_config.py"
BUILD_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "build.yml"
CI_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
FIREWALL_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci-quality-firewall.yml"
DIAGNOSTIC_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "diagnostic-trial.yml"
SPEC = importlib.util.spec_from_file_location("validate_ci_config", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
validate_ci_config = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validate_ci_config)


def _load_config(path: Path) -> tuple[object, dict]:
    validator = validate_ci_config.CIValidator(PROJECT_ROOT)
    config = validator.validate_yaml_syntax(path)
    assert config is not None
    return validator, config


def _mutated_build_workflow(tmp_path: Path, old: str, new: str) -> Path:
    return _mutated_workflow(BUILD_WORKFLOW_PATH, tmp_path, old, new)


def _mutated_workflow(source_path: Path, tmp_path: Path, old: str, new: str) -> Path:
    source = source_path.read_text(encoding="utf-8")
    assert old in source
    path = tmp_path / source_path.name
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    return path


def _build_workflow_without_upload_path(tmp_path: Path, upload_path: str) -> Path:
    lines = BUILD_WORKFLOW_PATH.read_text(encoding="utf-8").splitlines(keepends=True)
    filtered_lines = [line for line in lines if line.strip() != upload_path]
    assert len(filtered_lines) == len(lines) - 1

    path = tmp_path / "build.yml"
    path.write_text("".join(filtered_lines), encoding="utf-8")
    return path


FIREWALL_SENSITIVE_STEP_CASES = (
    pytest.param(
        {"uses": "actions/checkout@pinned", "with": {"ref": "${{ needs.preflight.outputs.head_sha }}"}},
        id="checkout",
    ),
    pytest.param(
        {"uses": "actions/setup-python@pinned", "with": {"cache": "pip"}},
        id="setup-python-cache",
    ),
    pytest.param(
        {"uses": "actions/setup-node@pinned", "with": {"cache": "npm"}},
        id="setup-node-cache",
    ),
    pytest.param({"uses": "actions/cache@pinned"}, id="cache"),
    pytest.param({"uses": "actions/cache/restore@pinned"}, id="cache-restore"),
    pytest.param({"uses": "actions/cache/save@pinned"}, id="cache-save"),
    pytest.param({"uses": "actions/upload-artifact@pinned"}, id="artifact-upload"),
    pytest.param({"uses": "codecov/codecov-action@pinned"}, id="codecov-upload"),
)


FIREWALL_NON_PRODUCER_STEP_CASES = (
    pytest.param(
        {"uses": "actions/setup-python@pinned", "with": {"python-version": "3.12"}},
        id="setup-python-without-cache",
    ),
    pytest.param(
        {"uses": "actions/setup-node@pinned", "with": {"node-version": "22"}},
        id="setup-node-without-cache",
    ),
    pytest.param({"uses": "actions/download-artifact@pinned"}, id="artifact-download"),
    pytest.param({"run": "echo report-only"}, id="run-step"),
)


def test_build_workflow_coverage_contract_passes_repo_config() -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)

    assert validator.validate_build_coverage_contract(BUILD_WORKFLOW_PATH, config) is True
    assert validator.errors == []


def test_build_workflow_ci_gate_contract_passes_repo_config() -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is True
    assert validator.errors == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", "Docker advisory"),
        ("runs-on", "ubuntu-24.04-arm"),
        ("timeout-minutes", 360),
        ("needs", []),
        ("if", "always()"),
        ("permissions", {"contents": "write"}),
        ("continue-on-error", True),
        ("steps", None),
    ],
)
def test_docker_runtime_gate_rejects_job_contract_drift(field: str, value: object) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    config["jobs"]["docker-cpu-runtime"][field] = value

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("build.yml:docker-cpu-runtime:" in error for error in validator.errors)


@pytest.mark.parametrize("field,value", [("if", "false"), ("continue-on-error", True)])
def test_docker_runtime_gate_rejects_skipped_or_advisory_steps(field: str, value: object) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    steps = config["jobs"]["docker-cpu-runtime"]["steps"]
    step = next(step for step in steps if "run" in step)
    step[field] = value

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("Steps must not skip or continue on error" in error for error in validator.errors)


def test_docker_runtime_gate_rejects_unpinned_or_additional_actions() -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    config["jobs"]["docker-cpu-runtime"]["steps"].append({"uses": "docker/setup-buildx-action@v3"})

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("Must use only the pinned repository checkout action" in error for error in validator.errors)


DOCKER_RUNTIME_COMMAND_STEPS = (
    ("Build CPU runtime image", "build"),
    ("Validate default CPU runtime offline", "run"),
    ("Build full GPU runtime image", "build"),
    ("Validate default GPU runtime offline without hardware", "run"),
)


@pytest.mark.parametrize("step_name,_command", DOCKER_RUNTIME_COMMAND_STEPS)
@pytest.mark.parametrize("mutation", ["missing", "commented", "suppressed", "skip", "advisory", "shell"])
def test_docker_runtime_gate_rejects_bypassed_image_build_or_probe(step_name: str, _command: str, mutation: str) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    steps = config["jobs"]["docker-cpu-runtime"]["steps"]
    step = next(step for step in steps if step.get("name") == step_name)
    if mutation == "missing":
        steps.remove(step)
    elif mutation == "commented":
        step["run"] = "\n".join(f"# {line}" for line in step["run"].splitlines())
    elif mutation == "suppressed":
        step["run"] += " || true"
    elif mutation == "skip":
        step["if"] = "false"
    elif mutation == "advisory":
        step["continue-on-error"] = True
    else:
        step["shell"] = "bash {0} || true"

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("build.yml:docker-cpu-runtime:" in error for error in validator.errors)


@pytest.mark.parametrize("step_name,command", DOCKER_RUNTIME_COMMAND_STEPS)
@pytest.mark.parametrize("docker_fails", [False, True])
def test_docker_runtime_build_and_probe_shells_propagate_command_failures(
    tmp_path: Path, step_name: str, command: str, docker_fails: bool
) -> None:
    """Execute the saved shell with stub tools; no image build or container runs."""
    _, config = _load_config(BUILD_WORKFLOW_PATH)
    step = next(step for step in config["jobs"]["docker-cpu-runtime"]["steps"] if step.get("name") == step_name)
    tools = tmp_path / "bin"
    tools.mkdir()
    docker = tools / "docker"
    docker_script = '#!/bin/bash\nprintf "%s\\n" "$*" >> "$DOCKER_LOG"\n'
    docker_script += 'if [ "$1" = "$DOCKER_FAIL" ]; then exit 23; fi\n'
    docker.write_text(docker_script, encoding="utf-8")
    docker.chmod(0o755)
    timeout = tools / "timeout"
    timeout.write_text('#!/bin/bash\nshift\nexec "$@"\n', encoding="utf-8")
    timeout.chmod(0o755)
    log = tmp_path / "docker.log"
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", step["run"]],
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "DOCKER_LOG": str(log),
            "DOCKER_FAIL": command if docker_fails else "",
            "GITHUB_RUN_ID": "123",
            "GITHUB_RUN_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == (23 if docker_fails else 0), result.stdout + result.stderr
    calls = [shlex.split(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert calls[0][0] == command
    assert "--gpus" not in calls[0] and "--user" not in calls[0]
    if command == "run":
        assert calls[-1] == ["rm", "-f", f"tp-{'gpu' if 'GPU' in step_name else 'cpu'}-runtime-123-1"]


@pytest.mark.parametrize("missing_contract", ["job", "output", "dependency", "enforcement", "comment-only-enforcement"])
def test_docker_runtime_gate_rejects_missing_scheduling_or_aggregation(missing_contract: str) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    jobs = config["jobs"]
    if missing_contract == "job":
        del jobs["docker-cpu-runtime"]
    elif missing_contract == "output":
        del jobs["preflight"]["outputs"]["run_docker"]
    elif missing_contract == "dependency":
        jobs["ci_gate"]["needs"].remove("docker-cpu-runtime")
    else:
        enforcement = next(step for step in jobs["ci_gate"]["steps"] if step.get("name") == "Enforce pass/fail")
        enforcement["run"] = "echo Docker aggregation removed"
        if missing_contract == "comment-only-enforcement":
            enforcement["run"] += "\n# ${{ needs.preflight.outputs.run_docker }}\n# ${{ needs['docker-cpu-runtime'].result }}"

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert validator.errors


@pytest.mark.parametrize("field,value", [("if", "false"), ("continue-on-error", True)])
def test_docker_runtime_gate_rejects_bypassed_aggregator(field: str, value: object) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    config["jobs"]["ci_gate"][field] = value

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("Docker result aggregation must always run" in error for error in validator.errors)


@pytest.mark.parametrize("field,value", [("if", "false"), ("continue-on-error", True)])
def test_docker_runtime_gate_rejects_bypassed_enforcement(field: str, value: object) -> None:
    validator, config = _load_config(BUILD_WORKFLOW_PATH)
    enforcement = next(step for step in config["jobs"]["ci_gate"]["steps"] if step.get("name") == "Enforce pass/fail")
    enforcement[field] = value

    assert validator.validate_ci_gate_contract(BUILD_WORKFLOW_PATH, config) is False
    assert any("Docker result enforcement must not skip or continue on error" in error for error in validator.errors)


@pytest.mark.parametrize("run_full", ["true", "false"], ids=["full", "lightweight"])
@pytest.mark.parametrize(
    "run_docker,docker_result,passes",
    [
        ("true", "success", True),
        ("true", "failure", False),
        ("true", "cancelled", False),
        ("true", "skipped", False),
        ("true", "", False),
        ("false", "success", True),
        ("false", "skipped", True),
        ("false", "failure", False),
        ("false", "cancelled", False),
        ("false", "", False),
        ("", "skipped", False),
        ("invalid", "success", False),
    ],
)
def test_ci_gate_executes_docker_result_contract_in_every_mode(
    tmp_path: Path, run_full: str, run_docker: str, docker_result: str, passes: bool
) -> None:
    _, config = _load_config(BUILD_WORKFLOW_PATH)
    steps = config["jobs"]["ci_gate"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == "Enforce pass/fail")
    script = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))
    values = {
        "needs.preflight.outputs.run_full": run_full,
        "needs.preflight.outputs.run_frontdoor": "false",
        "needs.preflight.outputs.run_docker": run_docker,
        "needs.lightweight.result": "success",
        "needs['dependency-constraints'].result": "success",
        "needs['frontdoor-contract'].result": "success",
        "needs['docker-cpu-runtime'].result": docker_result,
        "needs.lint.result": "success",
        "needs.typecheck.result": "success",
        "needs.test.result": "success",
        "needs['generate-manifest'].result": "success",
    }

    def render_expression(match: re.Match[str]) -> str:
        return values[match.group(1).strip()]

    rendered = re.sub(r"\$\{\{\s*(.*?)\s*\}\}", render_expression, script)
    github_env = tmp_path / "github-env"
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-c", rendered],
        env={"GITHUB_ENV": str(github_env)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == (0 if passes else 1), result.stdout + result.stderr
    assert f"GATE_STATUS={'success' if passes else 'failure'}" in github_env.read_text(encoding="utf-8")


def test_worker_request_contract_runs_in_blocking_frontdoor_job() -> None:
    _, config = _load_config(BUILD_WORKFLOW_PATH)
    jobs = config["jobs"]
    classifier = jobs["preflight"]["steps"][0]["with"]["script"]
    assert r"/^cloudflare\/transformationportal-worker\//," in classifier.split("const frontdoorMatchers = [", 1)[1]

    job = jobs["frontdoor-contract"]
    assert not job.get("continue-on-error", False)
    steps = job["steps"]
    worker_step_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("run") == "npm --prefix cloudflare/transformationportal-worker test"
    )
    assert any(
        step.get("uses", "").startswith("actions/setup-node@") and step.get("with", {}).get("node-version") == "22.23.5"
        for step in steps[:worker_step_index]
    )
    assert "if" not in steps[worker_step_index]
    assert not steps[worker_step_index].get("continue-on-error", False)


def test_build_workflow_wheel_smoke_loads_execution_plan_and_evidence_schemas() -> None:
    workflow_source = BUILD_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "from transformation_portal.core.execution_plan import (" in workflow_source
    assert "load_execution_plan_schema" in workflow_source
    assert "load_execution_evidence_schema" in workflow_source
    assert "Draft202012Validator.check_schema(evidence_schema)" in workflow_source
    assert "evidence_validator.validate(representative_evidence)" in workflow_source
    assert 'invalid_evidence["schema"] = "tp.lux.execution.evidence.v2"' in workflow_source
    assert "get_run_card_schema_path" in workflow_source
    assert "load_run_card_schema" in workflow_source
    assert 'for run_card_version in ("v1", "v2"):' in workflow_source
    assert 'assert "site-packages" in run_card_schema_path.as_posix()' in workflow_source
    assert "run-card installed-wheel schema smoke passed" in workflow_source
    assert "load_resolved_invocation_schema" in workflow_source
    assert "adapt_resolved_invocation_json" in workflow_source
    assert "UnsupportedExecutionPlanSchema" in workflow_source
    assert "ResolvedInvocationCompatibilityError" in workflow_source
    assert "parse_execution_plan_json(plan.to_canonical_json())" in workflow_source
    assert 'frozen_fastvlm_fields = {"model_path", "review_model_path", "max_tokens", "temperature"}' in workflow_source
    assert "execution plan installed-wheel contract smoke passed" in workflow_source


def test_build_workflow_ci_gate_rejects_duplicate_check_publisher(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "    permissions: {}\n\n    steps:",
        """    permissions:
      checks: write

    steps:
      - name: Publish Dedicated CI Gate Check
        uses: actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3
        with:
          script: |
            await github.rest.checks.create({name: 'CI Gate'});
""",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_ci_gate_contract(workflow_path, config) is False
    assert any("must not request token permissions" in error for error in validator.errors)
    assert any("Must not publish a duplicate dedicated CI Gate check" in error for error in validator.errors)
    assert any("Must not call github.rest.checks.create" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_passes_repo_config() -> None:
    validator, config = _load_config(FIREWALL_WORKFLOW_PATH)

    assert validator.validate_firewall_checkout_trust_contract(FIREWALL_WORKFLOW_PATH, config) is True
    assert validator.errors == []


def test_firewall_core_parallelism_preserves_selection_and_coverage_contract() -> None:
    _, canonical_config = _load_config(BUILD_WORKFLOW_PATH)
    canonical_test_timeout = canonical_config["jobs"]["test"]["timeout-minutes"]
    marker = (
        "(unit or security or regression or golden or integration) and not ml and not slow and not benchmark and not stress"
    )
    for workflow_path in (CI_WORKFLOW_PATH, FIREWALL_WORKFLOW_PATH):
        _, config = _load_config(workflow_path)
        job = config["jobs"]["test-core"]
        step = next(step for step in job["steps"] if "python -m pytest -v tests/" in step.get("run", ""))
        command = step["run"].split("python -m pytest", 1)[1].replace("${{ matrix.python-version }}", "3.12")
        args = shlex.split(command)

        assert "-n" in args, workflow_path.name
        assert args[args.index("-n") + 1] == "auto", workflow_path.name
        assert args[args.index("-m") + 1] == marker, workflow_path.name
        assert "--cov=src/transformation_portal" in args
        assert "--cov-config=pyproject.toml" in args
        assert {"--cov-report=xml", "--cov-report=term", "--cov-report=html"} <= set(args)
        assert not job.get("continue-on-error", False)
        assert not step.get("continue-on-error", False)
        if workflow_path == FIREWALL_WORKFLOW_PATH:
            assert job["timeout-minutes"] == canonical_test_timeout
            assert "--json-report" in args
            assert "--json-report-file=test-results/core-py3.12.json" in args


def test_firewall_upstream_workflow_identity_passes_repo_config() -> None:
    for workflow_path in (BUILD_WORKFLOW_PATH, FIREWALL_WORKFLOW_PATH, DIAGNOSTIC_WORKFLOW_PATH):
        validator, config = _load_config(workflow_path)

        assert validator.validate_firewall_upstream_workflow_identity(workflow_path, config) is True
        assert validator.errors == []


def test_firewall_upstream_workflow_identity_rejects_renamed_build(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        BUILD_WORKFLOW_PATH,
        tmp_path,
        "name: CI (Lint, Tests & Manifest)\n",
        "name: Alternate CI\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_upstream_workflow_identity(workflow_path, config) is False
    assert any("Workflow name must match the reserved firewall upstream identity" in error for error in validator.errors)


def test_firewall_upstream_workflow_identity_rejects_duplicate_name(tmp_path: Path) -> None:
    source = DIAGNOSTIC_WORKFLOW_PATH.read_text(encoding="utf-8")
    original_name = next(line for line in source.splitlines() if line.startswith("name: "))
    workflow_path = tmp_path / DIAGNOSTIC_WORKFLOW_PATH.name
    workflow_path.write_text(
        source.replace(original_name, "name: CI (Lint, Tests & Manifest)", 1),
        encoding="utf-8",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_upstream_workflow_identity(workflow_path, config) is False
    assert any(
        "Non-build workflow must not claim the reserved firewall upstream identity" in error for error in validator.errors
    )


def test_firewall_upstream_identity_diagnostics_redact_reserved_name(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    sensitive_name = "SENSITIVE_WORKFLOW_IDENTITY_SENTINEL"
    monkeypatch.setattr(
        validate_ci_config.CIValidator,
        "FIREWALL_TRUSTED_UPSTREAM_WORKFLOW_NAME",
        sensitive_name,
    )

    build_validator, build_config = _load_config(BUILD_WORKFLOW_PATH)
    assert build_validator.validate_firewall_upstream_workflow_identity(BUILD_WORKFLOW_PATH, build_config) is False
    assert sensitive_name not in "\n".join(build_validator.errors)

    non_build_validator, non_build_config = _load_config(DIAGNOSTIC_WORKFLOW_PATH)
    non_build_config["name"] = sensitive_name
    assert (
        non_build_validator.validate_firewall_upstream_workflow_identity(
            DIAGNOSTIC_WORKFLOW_PATH,
            non_build_config,
        )
        is False
    )
    assert sensitive_name not in "\n".join(non_build_validator.errors)

    workflow_path = tmp_path / "build.yml"
    workflow_path.write_text(BUILD_WORKFLOW_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["validate_ci_config.py", str(workflow_path)])

    with pytest.raises(SystemExit) as exc_info:
        validate_ci_config.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    rendered_output = captured.out + captured.err
    assert "build.yml: Workflow name must match the reserved firewall upstream identity" in rendered_output
    assert sensitive_name not in rendered_output


def test_firewall_checkout_trust_contract_rejects_cache_write_trigger(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        "    types: [completed]\n",
        "    types: [completed]\n  workflow_dispatch:\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("Must remain workflow_run-only" in error for error in validator.errors)


@pytest.mark.parametrize(
    ("old", "new", "expected_error"),
    (
        pytest.param(
            '    workflows: ["CI (Lint, Tests & Manifest)"]\n',
            '    workflows: ["Untrusted Alternate Workflow"]\n',
            "Upstream workflow must remain exactly CI (Lint, Tests & Manifest)",
            id="alternate-upstream-workflow",
        ),
        pytest.param(
            "    branches: [main, develop]\n",
            "    branches: [develop, main]\n",
            "Branch allowlist must remain the ordered main and develop list",
            id="reordered-branches",
        ),
        pytest.param(
            "    types: [completed]\n",
            "    types: [requested]\n",
            "Event type must remain exactly completed",
            id="pre-completion-event",
        ),
        pytest.param(
            "    types: [completed]\n",
            "    types: [completed]\n    secrets: inherit\n",
            "Trigger must define only workflows, branches, and types",
            id="unexpected-trigger-key",
        ),
    ),
)
def test_firewall_checkout_trust_contract_requires_exact_workflow_run_trigger(
    tmp_path: Path,
    old: str,
    new: str,
    expected_error: str,
) -> None:
    workflow_path = _mutated_workflow(FIREWALL_WORKFLOW_PATH, tmp_path, old, new)
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any(expected_error in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_mixed_trigger_ref_resolution(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        '          echo "head_sha=${{ github.event.workflow_run.head_sha }}" >> $GITHUB_OUTPUT\n',
        '          echo "head_sha=${{ github.sha }}" >> $GITHUB_OUTPUT\n',
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("resolve-ref must write only the trusted workflow_run" in error for error in validator.errors)
    assert any("must not mix direct-trigger and workflow_run refs" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_duplicate_head_sha_assignment(tmp_path: Path) -> None:
    trusted_assignment = '          echo "head_sha=${{ github.event.workflow_run.head_sha }}" >> $GITHUB_OUTPUT\n'
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        trusted_assignment,
        trusted_assignment + '          echo "head_sha=${MALICIOUS_SHA}" >> $GITHUB_OUTPUT\n',
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("resolve-ref must write only the trusted workflow_run" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_repository_override(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        "          ref: ${{ needs.preflight.outputs.head_sha }}\n",
        "          repository: attacker/untrusted\n          ref: ${{ needs.preflight.outputs.head_sha }}\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("Checkout must not override the trusted repository" in error for error in validator.errors)


@pytest.mark.parametrize(
    ("old", "new"),
    (
        pytest.param(
            "      should_run: ${{ steps.check.outputs.should_run }}\n",
            "      should_run: true\n",
            id="literal-should-run",
        ),
        pytest.param(
            "      head_sha: ${{ steps.resolve-ref.outputs.head_sha }}\n",
            "      head_sha: ${{ github.sha }}\n",
            id="untrusted-head-sha",
        ),
        pytest.param(
            "      head_branch: ${{ steps.resolve-ref.outputs.head_branch }}\n",
            "      head_branch: ${{ github.ref_name }}\n",
            id="untrusted-head-branch",
        ),
    ),
)
def test_firewall_checkout_trust_contract_requires_exact_preflight_output_mappings(
    tmp_path: Path,
    old: str,
    new: str,
) -> None:
    workflow_path = _mutated_workflow(FIREWALL_WORKFLOW_PATH, tmp_path, old, new)
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("Outputs must map exactly to the trusted check and resolve-ref steps" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_alternate_output_write(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        '          echo "head_branch=${{ github.event.workflow_run.head_branch }}" >> $GITHUB_OUTPUT\n',
        '          echo "head_branch=${{ github.event.workflow_run.head_branch }}" >> $GITHUB_OUTPUT\n'
        '          printf \'%s=%s\\n\' head_sha "${MALICIOUS_SHA}" >> "$GITHUB_OUTPUT"\n',
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("resolve-ref must write only the trusted workflow_run" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_obfuscated_extra_ref_write(tmp_path: Path) -> None:
    trusted_log = (
        '          echo "Testing commit: ${{ github.event.workflow_run.head_sha }} '
        '(branch: ${{ github.event.workflow_run.head_branch }})"\n'
    )
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        trusted_log,
        trusted_log
        + '          python3 -c \'import os; open(os.environ["GITHUB_"+"OUTPUT"], "a").write("head_sha=deadbeef\\\\n")\'\n',
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("resolve-ref must use only the trusted ref resolution script" in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_inverted_upstream_result_gate(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        '          if [ "$upstream_result" != "success" ]; then\n',
        '          if [ "$upstream_result" == "success" ]; then\n',
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("check must exactly gate should_run on a successful upstream result" in error for error in validator.errors)


@pytest.mark.parametrize(
    ("step_id", "replacement", "expected_error"),
    (
        pytest.param("check", "", "check must explicitly use the trusted bash shell", id="check-missing-shell"),
        pytest.param(
            "check",
            "        shell: /bin/true {0}\n",
            "check must explicitly use the trusted bash shell",
            id="check-custom-shell",
        ),
        pytest.param(
            "resolve-ref",
            "",
            "resolve-ref must explicitly use the trusted bash shell",
            id="resolve-missing-shell",
        ),
        pytest.param(
            "resolve-ref",
            "        shell: /bin/true {0}\n",
            "resolve-ref must explicitly use the trusted bash shell",
            id="resolve-custom-shell",
        ),
    ),
)
def test_firewall_checkout_trust_contract_requires_explicit_bash_shell(
    tmp_path: Path,
    step_id: str,
    replacement: str,
    expected_error: str,
) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        f"        id: {step_id}\n        shell: bash\n",
        f"        id: {step_id}\n{replacement}",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any(expected_error in error for error in validator.errors)


@pytest.mark.parametrize(
    ("old", "new", "expected_error"),
    (
        pytest.param(
            'env:\n  PYTHON_VERSION_LINT: "3.12"\n',
            'defaults:\n  run:\n    shell: /bin/true {0}\n\nenv:\n  PYTHON_VERSION_LINT: "3.12"\n',
            "Must not define workflow run defaults",
            id="workflow-shell-default",
        ),
        pytest.param(
            'env:\n  PYTHON_VERSION_LINT: "3.12"\n',
            'env:\n  BASH_ENV: /tmp/untrusted-bash-env\n  PYTHON_VERSION_LINT: "3.12"\n',
            "Workflow environment must match",
            id="workflow-bash-env",
        ),
        pytest.param(
            "    runs-on: ubuntu-latest\n    outputs:\n",
            "    runs-on: ubuntu-latest\n    defaults:\n      run:\n        shell: /bin/true {0}\n    outputs:\n",
            "Must not define execution overrides: defaults",
            id="preflight-shell-default",
        ),
        pytest.param(
            "        shell: bash\n        run: |\n",
            "        shell: bash\n        env:\n          BASH_ENV: /tmp/untrusted-bash-env\n        run: |\n",
            "check must not define execution overrides: env",
            id="check-bash-env",
        ),
    ),
)
def test_firewall_checkout_trust_contract_rejects_execution_overrides(
    tmp_path: Path,
    old: str,
    new: str,
    expected_error: str,
) -> None:
    workflow_path = _mutated_workflow(FIREWALL_WORKFLOW_PATH, tmp_path, old, new)
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any(expected_error in error for error in validator.errors)


def test_firewall_checkout_trust_contract_rejects_extra_preflight_step(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        "    steps:\n      - name: Check upstream CI result\n",
        "    steps:\n"
        "      - name: Prepare untrusted shell environment\n"
        "        shell: bash\n"
        "        run: echo 'BASH_ENV=/tmp/untrusted' >> \"$GITHUB_ENV\"\n"
        "      - name: Check upstream CI result\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("Must contain only the ordered check and resolve-ref steps" in error for error in validator.errors)


@pytest.mark.parametrize(
    ("old", "new", "expected_error"),
    (
        pytest.param(
            "      github.event.workflow_run.head_repository.full_name == github.repository &&\n",
            "",
            "Must admit only same-repository push or manual upstream runs",
            id="wrong-repository",
        ),
        pytest.param(
            "        github.event.workflow_run.event == 'workflow_dispatch'\n",
            "        github.event.workflow_run.event == 'pull_request'\n",
            "Must admit only same-repository push or manual upstream runs",
            id="wrong-upstream-event",
        ),
        pytest.param(
            "    branches: [main, develop]\n",
            "    branches: [main, develop, feature]\n",
            "Branch allowlist must remain the ordered main and develop list",
            id="wrong-branch",
        ),
        pytest.param(
            "          ref: ${{ needs.preflight.outputs.head_sha }}\n",
            "          ref: ${{ github.sha }}\n",
            "Checkout must use the trusted preflight head_sha",
            id="wrong-checkout-ref",
        ),
        pytest.param(
            """  group: >-
    ci-firewall-${{ github.event.workflow_run.head_repository.id }}-${{
    github.event.workflow_run.event }}-${{ github.event.workflow_run.head_branch }}
""",
            "  group: ci-firewall-${{ github.event.workflow_run.head_branch }}\n",
            "Group must isolate upstream repository, event, and branch",
            id="wrong-concurrency-domain",
        ),
        pytest.param(
            "    needs: [preflight, test-core, test-ml]\n",
            "    needs: [test-core, test-ml]\n",
            "Checkout consumers must depend directly on preflight",
            id="missing-direct-preflight-need",
        ),
    ),
)
def test_firewall_checkout_trust_contract_rejects_trust_boundary_mutations(
    tmp_path: Path,
    old: str,
    new: str,
    expected_error: str,
) -> None:
    workflow_path = _mutated_workflow(FIREWALL_WORKFLOW_PATH, tmp_path, old, new)
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any(expected_error in error for error in validator.errors)


@pytest.mark.parametrize(
    "condition",
    (
        pytest.param("always()", id="missing-should-run"),
        pytest.param(
            "always() || needs.preflight.outputs.should_run == 'true'",
            id="bypassable-should-run",
        ),
    ),
)
def test_firewall_checkout_trust_contract_requires_non_bypassable_should_run_gate(
    tmp_path: Path,
    condition: str,
) -> None:
    workflow_path = _mutated_workflow(
        FIREWALL_WORKFLOW_PATH,
        tmp_path,
        "    if: needs.preflight.outputs.should_run == 'true'\n",
        f"    if: {condition}\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_firewall_checkout_trust_contract(workflow_path, config) is False
    assert any("must require the trusted preflight should_run output" in error for error in validator.errors)


@pytest.mark.parametrize("sensitive_step", FIREWALL_SENSITIVE_STEP_CASES)
def test_firewall_checkout_trust_contract_enforces_provenance_for_all_sensitive_steps(sensitive_step: dict) -> None:
    validator, config = _load_config(FIREWALL_WORKFLOW_PATH)
    config["jobs"]["missing-direct-need"] = {
        "if": "needs.preflight.outputs.should_run == 'true'",
        "steps": [sensitive_step],
    }
    config["jobs"]["bypassable-producer"] = {
        "needs": "preflight",
        "if": "always()",
        "steps": [sensitive_step],
    }

    assert validator.validate_firewall_checkout_trust_contract(FIREWALL_WORKFLOW_PATH, config) is False
    assert any("must depend directly on preflight" in error for error in validator.errors)
    assert any("must require the trusted preflight should_run output" in error for error in validator.errors)


@pytest.mark.parametrize("non_producer_step", FIREWALL_NON_PRODUCER_STEP_CASES)
def test_firewall_checkout_trust_contract_ignores_non_producers(non_producer_step: dict) -> None:
    validator, config = _load_config(FIREWALL_WORKFLOW_PATH)
    config["jobs"]["report-only"] = {"steps": [non_producer_step]}

    assert validator.validate_firewall_checkout_trust_contract(FIREWALL_WORKFLOW_PATH, config) is True
    assert validator.errors == []


def test_mypy_config_remains_root_linting_config() -> None:
    mypy_config = PROJECT_ROOT / "mypy.ini"
    assert mypy_config.exists()
    assert not (PROJECT_ROOT / "src" / "mypy.ini").exists()

    mypy_config_text = mypy_config.read_text(encoding="utf-8")
    for required_option in (
        "show_error_codes = True",
        "warn_redundant_casts = True",
        "no_implicit_optional = True",
        "strict_equality = True",
    ):
        assert required_option in mypy_config_text

    organization_doc = (PROJECT_ROOT / "docs" / "governance" / "REPO_ORGANIZATION.md").read_text(encoding="utf-8")
    assert "- **Testing and linting configuration**: `pyproject.toml`, `.pylintrc`, `mypy.ini`" in organization_doc
    assert ".flake8" not in organization_doc


def test_mypy_policy_contract_passes_repo_workflows() -> None:
    for workflow_path in (BUILD_WORKFLOW_PATH, CI_WORKFLOW_PATH, FIREWALL_WORKFLOW_PATH):
        validator, config = _load_config(workflow_path)

        assert validator.validate_mypy_policy_contract(workflow_path, config) is True
        assert validator.errors == []


@pytest.mark.parametrize("source_path", ["app.py", "src/transformation_portal/api/"])
def test_mypy_policy_contract_rejects_workflow_whitelist_drift(tmp_path: Path, source_path: str) -> None:
    workflow_path = _mutated_workflow(
        CI_WORKFLOW_PATH,
        tmp_path,
        f"            {source_path} \\\n",
        "",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_mypy_policy_contract(workflow_path, config) is False
    assert any("mypy whitelist must match" in error for error in validator.errors)


def test_mypy_policy_contract_requires_api_runtime_dependency(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        CI_WORKFLOW_PATH,
        tmp_path,
        ' "pydantic==2.13.3"',
        "",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_mypy_policy_contract(workflow_path, config) is False
    assert any("API mypy whitelist requires 'pydantic==2.13.3'" in error for error in validator.errors)


def test_mypy_policy_contract_requires_root_mypy_ini_config(tmp_path: Path) -> None:
    workflow_path = _mutated_workflow(
        BUILD_WORKFLOW_PATH,
        tmp_path,
        "          mypy --config-file=mypy.ini \\\n",
        "          mypy --config-file=pyproject.toml \\\n",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_mypy_policy_contract(workflow_path, config) is False
    assert any("must use --config-file=mypy.ini" in error for error in validator.errors)


def test_build_workflow_coverage_upload_must_be_core_only(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "if: always() && matrix.test-type == 'core'",
        "if: always()",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("Coverage upload step must be guarded" in error for error in validator.errors)


def test_build_workflow_ml_leg_keeps_no_cov_fast_path(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(tmp_path, 'COV_FLAGS="--no-cov"', 'COV_FLAGS=""')
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must scope '--no-cov' to the ML matrix leg" in error for error in validator.errors)


def test_build_workflow_ml_no_cov_must_be_scoped_to_ml_branch(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        'if [ "${{ matrix.test-type }}" = "ml" ]; then',
        "if true; then",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must scope '--no-cov' to the ML matrix leg" in error for error in validator.errors)


def test_build_workflow_core_leg_keeps_xml_coverage_generation(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(tmp_path, "--cov-report=xml ", "")
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any(
        "Core test leg must retain coverage generation flags: '--cov-report=xml'" in error for error in validator.errors
    )


def test_build_workflow_core_leg_keeps_branch_coverage_enforcement(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_per_package_branch_coverage.py coverage.xml || rc=$?",
        "echo branch coverage enforcement removed",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must retain branch coverage enforcement check" in error for error in validator.errors)


def test_build_workflow_core_leg_rejects_branch_coverage_dry_run(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_per_package_branch_coverage.py coverage.xml || rc=$?",
        "python scripts/ci/check_per_package_branch_coverage.py coverage.xml --dry-run || rc=$?",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must enforce branch coverage without --dry-run" in error for error in validator.errors)


def test_build_workflow_core_leg_rejects_branch_coverage_dry_run_with_spacing(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_per_package_branch_coverage.py coverage.xml || rc=$?",
        "python scripts/ci/check_per_package_branch_coverage.py coverage.xml  \\\n            --dry-run || rc=$?",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must enforce branch coverage without --dry-run" in error for error in validator.errors)


def test_build_workflow_core_leg_keeps_cold_zone_touched_file_evidence(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_cold_zone_touched_files.py coverage.xml --compare-ref origin/main || rc=$?",
        "echo cold-zone touched-file evidence removed",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must retain cold-zone touched-file coverage evidence check" in error for error in validator.errors)


def test_build_workflow_core_leg_requires_touched_file_compare_ref(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_cold_zone_touched_files.py coverage.xml --compare-ref origin/main || rc=$?",
        "python scripts/ci/check_cold_zone_touched_files.py coverage.xml || rc=$?",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must retain cold-zone touched-file coverage evidence check" in error for error in validator.errors)


def test_build_workflow_core_leg_accepts_equals_form_compare_ref(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "python scripts/ci/check_cold_zone_touched_files.py coverage.xml --compare-ref origin/main || rc=$?",
        "python scripts/ci/check_cold_zone_touched_files.py coverage.xml --compare-ref=origin/main || rc=$?",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is True
    assert validator.errors == []


def test_build_workflow_core_leg_fetches_cold_zone_compare_ref(tmp_path: Path) -> None:
    workflow_path = _mutated_build_workflow(
        tmp_path,
        "git fetch --no-tags --depth=1 origin main:refs/remotes/origin/main || rc=$?",
        "echo origin main fetch removed",
    )
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("must fetch origin/main before cold-zone touched-file evidence" in error for error in validator.errors)


def test_build_workflow_coverage_upload_keeps_html_artifact_path(tmp_path: Path) -> None:
    workflow_path = _build_workflow_without_upload_path(tmp_path, "htmlcov/")
    validator, config = _load_config(workflow_path)

    assert validator.validate_build_coverage_contract(workflow_path, config) is False
    assert any("Coverage upload path must include 'htmlcov/'" in error for error in validator.errors)


@pytest.mark.parametrize("workflow", ["build.yml", "frontdoor-deployment-gate.yml"])
def test_frontdoor_workflows_pin_the_patched_node_runtime(workflow: str) -> None:
    """A rolling major may reuse a runner-cached release below the security floor."""
    _, config = _load_config(PROJECT_ROOT / ".github" / "workflows" / workflow)
    node_steps = [
        step
        for job in config["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("actions/setup-node@")
    ]
    assert node_steps, f"{workflow} must install its supported Node runtime"
    for step in node_steps:
        assert step["with"]["node-version"] == "22.23.5"
        assert "node-version-file" not in step["with"]


@pytest.mark.parametrize(
    ("available_kib", "skips_cleanup"),
    [(41 * 1024 * 1024, True), (40 * 1024 * 1024, True), (40 * 1024 * 1024 - 1, False), ("unavailable", False), (None, False)],
)
def test_build_workflow_conditions_lint_disk_cleanup_on_available_space(available_kib, skips_cleanup):
    _, config = _load_config(BUILD_WORKFLOW_PATH)
    cleanup = next(
        step["run"] for step in config["jobs"]["lint"]["steps"] if step.get("name") == "Maximize available disk space"
    )
    awk = shutil.which("awk")
    assert awk is not None
    measure_disk = (
        "return 1"
        if available_kib is None
        else f"printf '%s\\n' 'Filesystem 1024-blocks Used Available Capacity Mounted' '/dev/root 1 1 {available_kib} 1% /'"
    )
    mock_commands = f"""
PATH=/nonexistent
df() {{
    if [[ $1 == -Pk ]]; then
        {measure_disk}
    else
        printf 'disk usage\\n'
    fi
}}
awk() {{ {shlex.quote(awk)} "$@"; }}
sudo() {{ printf 'sudo %s\\n' "$*"; }}
docker() {{ printf 'docker %s\\n' "$*"; }}
"""
    result = subprocess.run(["bash", "-c", mock_commands + cleanup], capture_output=True, text=True, check=True)
    assert "Initial disk usage:" in result.stdout
    assert ("Skipping lint runner cleanup" in result.stdout) is skips_cleanup
    assert ("Disk usage after cleanup:" in result.stdout) is not skips_cleanup
    assert ("sudo rm -rf /usr/share/dotnet" in result.stdout) is not skips_cleanup
    assert ("docker system prune -af --volumes" in result.stdout) is not skips_cleanup


def test_build_workflow_keeps_docker_capacity_and_test_disk_cleanup():
    _, config = _load_config(BUILD_WORKFLOW_PATH)
    jobs = config["jobs"]
    lint_final = next(step for step in jobs["lint"]["steps"] if step.get("name") == "Record final lint disk usage")
    assert lint_final["if"] == "always()"
    assert lint_final["run"] == "df -Pk /"
    test_cleanup = next(step["run"] for step in jobs["test"]["steps"] if step.get("name") == "Maximize available disk space")
    assert "docker system prune -af --volumes" in test_cleanup
    assert "free_kib" not in test_cleanup

    docker_steps = {step.get("name"): step.get("run", "") for step in jobs["docker-cpu-runtime"]["steps"]}
    for step_name in ("Reserve Docker build disk space", "Verify GPU build disk space"):
        assert "df -Pk /" in docker_steps[step_name]
        assert "free_kib < 30 * 1024 * 1024" in docker_steps[step_name]
