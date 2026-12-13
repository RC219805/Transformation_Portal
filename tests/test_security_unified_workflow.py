from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename
from packaging.version import Version

pytestmark = [pytest.mark.unit, pytest.mark.security]

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "security-unified.yml"
AUDIT_STEP_NAME = "Run pip-audit (BLOCKING on any advisory)"
FASTVLM_AUDIT_STEP_NAME = "Audit the pinned FastVLM runtime"
EDITORIAL_AUDIT_STEP_NAME = "Audit the hashed editorial lock"
NPM_SETUP_STEP_NAME = "Set up patched Node 22 for npm audit"
NPM_ACTIVATION_STEP_NAME = "Activate governed npm for audits"
NPM_AUDIT_STEP_NAME = "Audit committed npm locks"
NPM_PROJECTS = (".", "cloudflare/transformationportal-worker", "web/secure-landing")


def _load_workflow() -> dict:
    return yaml.load(WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _workflow_step(name: str, job: str = "dependency-scan") -> dict:
    steps = _load_workflow()["jobs"][job]["steps"]
    return next(step for step in steps if step.get("name") == name)


def test_required_dependency_security_check_runs_for_every_main_pull_request() -> None:
    workflow = _load_workflow()
    pull_request = workflow["on"]["pull_request"]
    job = workflow["jobs"]["dependency-scan"]

    assert pull_request["branches"] == ["main"]
    assert not {"paths", "paths-ignore", "branches-ignore", "types"}.intersection(pull_request)
    assert "pull_request_target" not in workflow["on"]
    assert job["name"] == "Dependency Security"
    assert "if" not in job, "a required security check must not skip draft, fork, or bot-authored pull requests"
    assert job.get("continue-on-error", "false") == "false"


def test_required_dependency_security_check_is_read_only_and_bounded() -> None:
    workflow = _load_workflow()
    job = workflow["jobs"]["dependency-scan"]

    assert workflow["permissions"] == {"contents": "read"}, "sibling PR jobs also execute checked-out source"
    assert job["permissions"] == {"contents": "read"}
    assert 1 <= int(job["timeout-minutes"]) <= 30
    assert _workflow_step("Checkout")["with"]["persist-credentials"] == "false"
    assert "secrets." not in json.dumps(job), "fork pull requests must not depend on unavailable repository secrets"


@pytest.mark.parametrize(
    "step_name",
    [
        AUDIT_STEP_NAME,
        "Check unsafe torch.load() usage (CVE-2025-32434)",
        "Check Accelerate checkpoint loader reachability",
        FASTVLM_AUDIT_STEP_NAME,
        EDITORIAL_AUDIT_STEP_NAME,
        NPM_SETUP_STEP_NAME,
        NPM_ACTIVATION_STEP_NAME,
        NPM_AUDIT_STEP_NAME,
    ],
)
def test_required_dependency_security_evidence_cannot_skip_or_ignore_failure(step_name: str) -> None:
    step = _workflow_step(step_name)

    assert "if" not in step
    assert step.get("continue-on-error", "false") == "false"


def test_fastvlm_audit_scans_exact_pins_without_resolving_or_installing_packages() -> None:
    requirement = "config/fastvlm_runtime_requirements.txt"
    assert shlex.split(_workflow_step(FASTVLM_AUDIT_STEP_NAME)["run"]) == [
        "pip-audit",
        "--strict",
        "--no-deps",
        "--disable-pip",
        "--requirement",
        requirement,
    ]
    assert requirement in _load_workflow()["on"]["push"]["paths"]
    step_names = [step.get("name") for step in _load_workflow()["jobs"]["dependency-scan"]["steps"]]
    assert step_names.index("Install security tools") < step_names.index(FASTVLM_AUDIT_STEP_NAME)


def test_editorial_audit_publishes_separate_evidence_after_scanning() -> None:
    names = [step.get("name") for step in _load_workflow()["jobs"]["dependency-scan"]["steps"]]
    assert (
        names.index("Install security tools") < names.index(EDITORIAL_AUDIT_STEP_NAME) < names.index("Upload Security Reports")
    )
    upload = _workflow_step("Upload Security Reports")
    assert upload["if"] == "always()"
    assert upload["with"]["path"].splitlines() == ["audit-report.json", "editorial-audit-report.json"]


@pytest.mark.parametrize(
    ("case", "scanner_exit", "diagnostic"),
    [
        ("clean", 0, "advisories=0"),
        ("omission", 0, "missing rawpy=="),
        ("wrong-version", 0, "expected rawpy=="),
        ("skipped", 0, "skipped package rawpy"),
        ("duplicate", 0, "duplicate package rawpy"),
        ("advisory", 1, "advisories=1"),
        ("advisory", 0, "scanner exit 0 disagrees"),
        ("clean", 2, "scanner exit 2 disagrees"),
        ("missing-report", 0, "Invalid editorial audit evidence"),
        ("stale", 0, "Invalid editorial audit evidence"),
    ],
)
def test_editorial_step_requires_every_pin_and_blocks_advisories(
    tmp_path: Path, case: str, scanner_exit: int, diagnostic: str
) -> None:
    # Build the scanner fixture independently of the lock parser under test.
    lock = REPO_ROOT / "requirements/locks/editorial-darwin-arm64-py312.txt"
    artifacts = json.loads(lock.with_suffix(".json").read_bytes())["artifacts"]
    records = []
    for artifact in artifacts.values():
        filename = Path(unquote(urlsplit(artifact["url"]).path)).name
        name, version, _, _ = parse_wheel_filename(filename)
        records.append({"name": name, "version": str(version), "vulns": []})
    rawpy = next(record for record in records if record["name"] == "rawpy")
    if case == "omission":
        records.remove(rawpy)
    elif case == "wrong-version":
        rawpy["version"] = "0.0.1"
    elif case == "skipped":
        rawpy["skip_reason"] = "unavailable"
    elif case == "duplicate":
        records.append(dict(rawpy, name="RawPy"))
    elif case == "advisory":
        rawpy["vulns"] = [{"id": "PYSEC-TEST"}]

    fixture = "" if case == "missing-report" else json.dumps({"dependencies": records})
    report = tmp_path / "editorial-audit-report.json"
    if case == "stale":
        report.write_text(fixture, encoding="utf-8")
    (tmp_path / "fixture.json").write_text(fixture, encoding="utf-8")
    scanner = tmp_path / "pip-audit"
    scanner.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > args.txt\ncat fixture.json\nexit "$SCAN_EXIT"\n',
        encoding="utf-8",
    )
    scanner.chmod(0o700)
    env = os.environ.copy()
    env.update(
        PATH=f"{tmp_path}:{Path(sys.executable).parent}:{env['PATH']}",
        PYTHONPATH=str(REPO_ROOT),
        SCAN_EXIT=str(scanner_exit),
    )
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", _workflow_step(EDITORIAL_AUDIT_STEP_NAME)["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == int(case != "clean" or scanner_exit != 0), result.stderr
    assert diagnostic in result.stdout + result.stderr
    assert report.read_text() == fixture
    if case == "stale":
        assert not (tmp_path / "args.txt").exists()
        return
    assert (tmp_path / "args.txt").read_text().splitlines() == [
        "--strict",
        "--disable-pip",
        "--require-hashes",
        "--requirement",
        str(lock),
        "--format",
        "json",
    ]


def test_npm_audits_use_the_frontdoor_ci_toolchain_without_package_manager_caching() -> None:
    setup = _workflow_step(NPM_SETUP_STEP_NAME)
    activation = _workflow_step(NPM_ACTIVATION_STEP_NAME)["run"]
    build = yaml.load((WORKFLOW_PATH.parent / "build.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    frontdoor_steps = build["jobs"]["frontdoor-contract"]["steps"]
    frontdoor_setup = next(step for step in frontdoor_steps if step.get("uses", "").startswith("actions/setup-node@"))
    assert setup["uses"] == frontdoor_setup["uses"]
    assert setup["with"] == {"node-version": frontdoor_setup["with"]["node-version"], "package-manager-cache": "false"}
    for project in NPM_PROJECTS:
        package = json.loads((REPO_ROOT / project / "package.json").read_text(encoding="utf-8"))
        name, version = package["packageManager"].split("@")
        assert name == "npm"
        assert f"npm install --global npm@{version} --ignore-scripts " in activation
        assert f'test "$(npm --version)" = "{version}"' in activation
        lock = (Path(project) / "package-lock.json").as_posix()
        assert lock in _load_workflow()["on"]["push"]["paths"]


@pytest.mark.parametrize("failing_project", ["", "."])
def test_npm_audit_checks_every_committed_lock_and_preserves_failure(tmp_path: Path, failing_project: str) -> None:
    npm = tmp_path / "npm"
    npm.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$AUDIT_INVOCATIONS"\ntest "$2" != "$AUDIT_FAILURE"\n',
        encoding="utf-8",
    )
    npm.chmod(npm.stat().st_mode | stat.S_IXUSR)
    invocations = tmp_path / "npm-invocations.txt"
    env = os.environ.copy()
    env.update(
        PATH=f"{tmp_path}:{env.get('PATH', '')}",
        AUDIT_INVOCATIONS=str(invocations),
        AUDIT_FAILURE=failing_project,
    )

    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _workflow_step(NPM_AUDIT_STEP_NAME)["run"]],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == int(bool(failing_project)), result.stderr
    assert invocations.read_text(encoding="utf-8").splitlines() == [
        f"--prefix {project} audit --package-lock-only --audit-level=info "
        "--include=prod --include=dev --include=optional --include=peer --ignore-scripts "
        "--registry=https://registry.npmjs.org"
        for project in NPM_PROJECTS
    ]


def _run_audit_step(tmp_path: Path, report: dict | None, audit_exit: int) -> subprocess.CompletedProcess[str]:
    fixture_path = tmp_path / "pip-audit-fixture.json"
    if report is not None:
        fixture_path.write_text(json.dumps(report), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pip_audit_path = bin_dir / "pip-audit"
    pip_audit_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [ -n "${PIP_AUDIT_FIXTURE:-}" ]; then cp "$PIP_AUDIT_FIXTURE" audit-report.json; fi',
                'exit "$PIP_AUDIT_EXIT"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    pip_audit_path.chmod(pip_audit_path.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "PIP_AUDIT_EXIT": str(audit_exit),
            "PIP_AUDIT_FIXTURE": str(fixture_path) if report is not None else "",
        }
    )
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _workflow_step(AUDIT_STEP_NAME)["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _report_with_vulnerabilities() -> dict:
    return {
        "dependencies": [
            {
                "name": "example-one",
                "version": "1.0",
                "vulns": [{"id": "PYSEC-1"}, {"id": "PYSEC-2"}],
            },
            {
                "name": "example-two",
                "version": "2.0",
                "vulns": [{"id": "PYSEC-3"}],
            },
            {"name": "local-package", "skip_reason": "not on PyPI"},
        ],
        "fixes": [],
    }


def test_pip_audit_step_blocks_and_counts_nested_findings(tmp_path: Path) -> None:
    result = _run_audit_step(tmp_path, _report_with_vulnerabilities(), audit_exit=1)

    assert result.returncode == 1
    assert "BLOCKED: Found 3 known vulnerability advisories" in result.stdout


def test_pip_audit_step_propagates_operational_failure(tmp_path: Path) -> None:
    report = {"dependencies": [{"name": "safe", "version": "1.0", "vulns": []}], "fixes": []}

    result = _run_audit_step(tmp_path, report, audit_exit=2)

    assert result.returncode == 2
    assert "BLOCKED: pip-audit failed with exit code 2" in result.stdout


def test_pip_audit_step_allows_a_clean_report(tmp_path: Path) -> None:
    report = {"dependencies": [{"name": "safe", "version": "1.0", "vulns": []}], "fixes": []}

    result = _run_audit_step(tmp_path, report, audit_exit=0)

    assert result.returncode == 0, result.stderr
    assert "No known vulnerability advisories found" in result.stdout


def test_pip_audit_step_defensively_blocks_findings_on_zero_exit(tmp_path: Path) -> None:
    result = _run_audit_step(tmp_path, _report_with_vulnerabilities(), audit_exit=0)

    assert result.returncode == 1
    assert "BLOCKED: Found 3 known vulnerability advisories" in result.stdout


def test_pip_audit_step_blocks_a_missing_report(tmp_path: Path) -> None:
    result = _run_audit_step(tmp_path, report=None, audit_exit=0)

    assert result.returncode == 1
    assert "BLOCKED: pip-audit did not produce audit-report.json" in result.stdout


def test_pip_audit_step_blocks_a_report_with_the_wrong_schema(tmp_path: Path) -> None:
    result = _run_audit_step(tmp_path, {"unexpected": []}, audit_exit=0)

    assert result.returncode != 0


def test_pip_audit_summary_counts_nested_findings(tmp_path: Path) -> None:
    (tmp_path / "audit-report.json").write_text(json.dumps(_report_with_vulnerabilities()), encoding="utf-8")
    summary_path = tmp_path / "step-summary.md"
    env = os.environ.copy()
    env["GITHUB_STEP_SUMMARY"] = str(summary_path)

    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _workflow_step("Security Scan Summary")["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "- Total vulnerabilities: 3" in summary_path.read_text(encoding="utf-8")


def test_pip_audit_workflow_contract_has_no_severity_or_top_level_count_fallback() -> None:
    audit_run = _workflow_step(AUDIT_STEP_NAME)["run"]
    summary_run = _workflow_step("Security Scan Summary")["run"]

    assert "AUDIT_EXIT=0" in audit_run
    assert 'exit "$AUDIT_EXIT"' in audit_run
    assert "[.dependencies[] | .vulns[]?] | length" in audit_run
    assert "[.dependencies[] | .vulns[]?] | length" in summary_run
    assert ".vulnerabilities" not in audit_run + summary_run
    assert ".severity" not in audit_run + summary_run


def test_security_tool_install_pins_a_non_vulnerable_setuptools() -> None:
    install_run = _workflow_step("Install security tools")["run"]
    declarations = [
        Requirement(token)
        for line in install_run.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
        for token in shlex.split(line)
        if token.lower().startswith("setuptools")
    ]

    assert '"pip==26.2.2"' in install_run
    assert len(declarations) == 1
    requirement = declarations[0]
    assert requirement.name == "setuptools"
    assert requirement.url is None and requirement.marker is None and not requirement.extras
    pins = list(requirement.specifier)
    assert len(pins) == 1 and pins[0].operator == "=="
    version = Version(pins[0].version)
    assert not version.is_prerelease and not version.is_devrelease and version.local is None
    assert version >= Version("84.1.0")
    assert '"setuptools==84.1.0"' in install_run


def _urllib3_requirement(relative_path: str) -> Requirement:
    lines = (REPO_ROOT / relative_path).read_text(encoding="utf-8").splitlines()
    requirements = [Requirement(line.split("#", 1)[0].strip()) for line in lines if line.strip().lower().startswith("urllib3")]
    assert len(requirements) == 1, f"{relative_path} must declare urllib3 exactly once"
    requirement = requirements[0]
    assert requirement.name.lower() == "urllib3"
    assert requirement.marker is None, f"{relative_path} must protect every supported target"
    assert requirement.url is None
    return requirement


def _urllib3_lock_version(relative_path: str) -> Version:
    specifiers = list(_urllib3_requirement(relative_path).specifier)
    assert len(specifiers) == 1 and specifiers[0].operator == "==", f"{relative_path} must pin urllib3 exactly"
    return Version(specifiers[0].version)


@pytest.mark.parametrize(
    "relative_path",
    ["requirements/base.in", "requirements/security.in", "requirements/da3-runtime-darwin-arm64.in"],
)
def test_dependency_inputs_exclude_vulnerable_urllib3(relative_path: str) -> None:
    # All three September 2026 urllib3 advisories are fixed starting with 2.8.0.
    requirement = _urllib3_requirement(relative_path)
    assert any(
        specifier.operator in {">=", ">"} and Version(specifier.version) >= Version("2.8.0")
        for specifier in requirement.specifier
    ), f"{relative_path} must retain an explicit patched urllib3 lower bound"


@pytest.mark.parametrize(
    "relative_path",
    [
        "requirements/all.txt",
        "requirements/base.txt",
        "requirements/dev.txt",
        "requirements/ci.txt",
        "requirements/security.txt",
        "requirements/ml-core-darwin-arm64.txt",
        "requirements/da3-runtime-darwin-arm64.txt",
        "config/fastvlm_runtime_requirements.txt",
    ],
)
def test_supported_dependency_closures_pin_patched_urllib3(relative_path: str) -> None:
    assert _urllib3_lock_version(relative_path) >= Version("2.8.0"), f"{relative_path} pins vulnerable urllib3"


def test_security_tools_cannot_downgrade_the_ci_urllib3_pin() -> None:
    # The workflow installs this independently compiled toolchain after base/CI.
    security_version = _urllib3_lock_version("requirements/security.txt")
    for relative_path in ("requirements/base.txt", "requirements/ci.txt"):
        assert security_version >= _urllib3_lock_version(relative_path), f"Security tools downgrade {relative_path} urllib3"


@pytest.mark.parametrize("filename", ["zz_last.py", "with spaces.sh", "with\nnewline.yaml", "deprecated/example.md"])
def test_unicode_workflow_scans_all_tracked_files_without_splitting(tmp_path: Path, filename: str) -> None:
    script_path = Path("scripts/validation/check_unicode_controls.py")
    (tmp_path / script_path.parent).mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / script_path, tmp_path / script_path)
    for index in range(105):
        (tmp_path / f"clean{index:03}.py").write_text("# clean\n", encoding="utf-8")
    bad_file = tmp_path / filename
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_text("# hidden\u202e\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    step = _workflow_step("Check for bidirectional Unicode", job="security-gates")

    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "Bidirectional Unicode U+202E" in result.stderr
