from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

pytestmark = [pytest.mark.unit, pytest.mark.security]

REPO_ROOT = Path(__file__).resolve().parents[2]
GOVERNED_PIP_PIN = "pip==26.2.2"
GOVERNED_SETUPTOOLS_PIN = "setuptools==84.1.0"
GOVERNED_LOCK_CLICK_PIN = "click==8.4.2"
SAFE_DETERMINISM_TOOLCHAIN = (
    f'python -m pip install --upgrade "{GOVERNED_PIP_PIN}" "{GOVERNED_SETUPTOOLS_PIN}" "wheel==0.46.2"'
)
PYPDF_SECURITY_FLOOR = "pypdf>=6.21.4"
GOVERNED_CI_TORCH_PIN = "torch==2.13.0"
GOVERNED_CI_TORCHVISION_PIN = "torchvision==0.28.0"


@pytest.mark.parametrize(
    ("workflow_path", "expected_occurrences"),
    [
        (".github/workflows/determinism-gate.yml", 2),
        (".github/workflows/determinism-cross-isa.yml", 2),
        (".github/workflows/diagnostic-trial.yml", 1),
    ],
)
def test_determinism_workflows_pin_non_vulnerable_bootstrap_tools(
    workflow_path: str,
    expected_occurrences: int,
) -> None:
    workflow = (REPO_ROOT / workflow_path).read_text(encoding="utf-8")

    assert workflow.count(SAFE_DETERMINISM_TOOLCHAIN) == expected_occurrences
    assert '"pip==24.0"' not in workflow
    assert '"setuptools==83.0.0"' not in workflow
    assert '"setuptools==69.0.3"' not in workflow
    assert '"wheel==0.42.0"' not in workflow


@pytest.mark.parametrize(
    ("workflow_path", "pip_command"),
    [
        (".github/workflows/secure-install-pilot.yml", "python -m pip"),
        (
            ".github/workflows/dependency-update.yml",
            '"${{ steps.setup-python.outputs.python-path }}" -I -m pip --isolated',
        ),
        (".github/workflows/ci-quality-firewall.yml", "python -m pip"),
    ],
)
def test_lock_generation_workflows_use_pip_tools_with_pip_26_support(
    workflow_path: str,
    pip_command: str,
) -> None:
    workflow = (REPO_ROOT / workflow_path).read_text(encoding="utf-8")

    assert f'{pip_command} install --upgrade "{GOVERNED_PIP_PIN}"' in workflow
    assert f'{pip_command} install "pip-tools==7.6.1" "{GOVERNED_LOCK_CLICK_PIN}"' in workflow
    assert '"pip-tools==7.6.0"' not in workflow
    assert '"pip-tools==7.5.3"' not in workflow
    assert '"pip-tools==7.5.2"' not in workflow


def _workflow_run_blocks(text: str) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    for index, line in enumerate(lines):
        if line.strip() != "run: |":
            continue
        run_indent = len(line) - len(line.lstrip(" "))
        block_lines: list[str] = []
        for candidate in lines[index + 1 :]:
            stripped = candidate.strip()
            indent = len(candidate) - len(candidate.lstrip(" "))
            if stripped and indent <= run_indent:
                break
            block_lines.append(candidate)
        blocks.append("\n".join(block_lines))
    return blocks


def _make_recipe_blocks(text: str) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    for index, line in enumerate(lines):
        if line.startswith((" ", "\t")) or ":" not in line:
            continue
        recipe_lines: list[str] = []
        for candidate in lines[index + 1 :]:
            if candidate.startswith("\t"):
                recipe_lines.append(candidate)
                continue
            if candidate.strip():
                break
        if recipe_lines:
            blocks.append("\n".join(recipe_lines))
    return blocks


def _build_constraint_contract_errors(block: str, pin_needle: str) -> list[str]:
    commands = [line.strip() for line in block.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    errors: list[str] = []
    if any("PIP_CONSTRAINT" in command for command in commands):
        errors.append("PIP_CONSTRAINT cannot replace an isolated-build constraint")

    for index, command in enumerate(commands):
        if "pip install" not in command or "-c requirements/constraints.txt" not in command:
            continue
        if "--build-constraint requirements/constraints.txt" not in command:
            errors.append(f"missing paired build constraint: {command}")
        if not any(pin_needle in prior for prior in commands[:index]):
            errors.append(f"governed pip bootstrap must precede constrained install: {command}")
    return errors


@pytest.mark.parametrize(
    ("relative_path", "pin_needle", "expected_constraint_count"),
    [
        ("Makefile", "pip==$(PIP_VERSION)", 2),
        (".github/workflows/enforcement.yml", GOVERNED_PIP_PIN, 5),
        (".github/workflows/security-unified.yml", GOVERNED_PIP_PIN, 2),
    ],
)
def test_pip_26_2_runtime_constraints_are_paired_after_bootstrap(
    relative_path: str,
    pin_needle: str,
    expected_constraint_count: int,
) -> None:
    text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    blocks = _make_recipe_blocks(text) if relative_path == "Makefile" else _workflow_run_blocks(text)
    constrained_blocks = [block for block in blocks if "-c requirements/constraints.txt" in block]

    assert "PIP_CONSTRAINT" not in text
    assert sum(block.count("-c requirements/constraints.txt") for block in constrained_blocks) == expected_constraint_count
    assert [error for block in constrained_blocks for error in _build_constraint_contract_errors(block, pin_needle)] == []


@pytest.mark.parametrize(
    "broken_block",
    [
        'python -m pip install --upgrade "pip==26.2.2"\npython -m pip install -c requirements/constraints.txt -r requirements-ci.txt',
        'python -m pip install --upgrade "pip==26.2.2"\nPIP_CONSTRAINT=requirements/constraints.txt python -m pip install -c requirements/constraints.txt -r requirements-ci.txt',
        'python -m pip install -c requirements/constraints.txt --build-constraint requirements/constraints.txt -r requirements-ci.txt\npython -m pip install --upgrade "pip==26.2.2"',
        'python -m pip install --upgrade "pip==26.2.2"\n# --build-constraint requirements/constraints.txt\npython -m pip install -c requirements/constraints.txt -r requirements-ci.txt',
    ],
)
def test_build_constraint_contract_rejects_unpaired_or_stale_configuration(broken_block: str) -> None:
    assert _build_constraint_contract_errors(broken_block, GOVERNED_PIP_PIN)


def test_core_make_targets_use_the_declared_pip_pin() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "PIP_VERSION := 26.2.2" in makefile
    assert makefile.count('pip install --upgrade "pip==$(PIP_VERSION)"') == 3


def test_firewall_resolver_matrix_uses_governed_pip_on_supported_python_versions() -> None:
    workflow = (REPO_ROOT / ".github/workflows/ci-quality-firewall.yml").read_text(encoding="utf-8")
    resolver_step = workflow.split("- name: Resolver simulation for requirements-ci", 1)[1].split("- name:", 1)[0]

    assert 'python-version: ["3.11", "3.12"]' in workflow
    assert f'python -m pip install --upgrade "{GOVERNED_PIP_PIN}"' in resolver_step


def test_ml_ci_fallbacks_install_the_governed_torch_pair_before_metadata_extras() -> None:
    installer = (REPO_ROOT / "scripts/ci/install_ml_test_dependencies.sh").read_text(encoding="utf-8")
    fallback = installer.split(
        'echo "No TP_CI_ML_LOCKFILE set; installing the governed CI torch baseline before ML core extras."',
        1,
    )[1].split("project_installed=1", 1)[0]
    enforcement = (REPO_ROOT / ".github/workflows/enforcement.yml").read_text(encoding="utf-8")
    layer2_install = enforcement.split("- name: Install ML dependencies with constraints", 1)[1].split("- name:", 1)[0]

    installer_torch = fallback.index(f'"{GOVERNED_CI_TORCH_PIN}"')
    installer_torchvision = fallback.index(f'"{GOVERNED_CI_TORCHVISION_PIN}"')
    installer_extra = fallback.index('".[ml-core]"')
    assert installer_torch < installer_extra
    assert installer_torchvision < installer_extra

    enforcement_torch = layer2_install.index(f'"{GOVERNED_CI_TORCH_PIN}"')
    enforcement_torchvision = layer2_install.index(f'"{GOVERNED_CI_TORCHVISION_PIN}"')
    enforcement_extra = layer2_install.index('".[ml]"')
    assert enforcement_torch < enforcement_extra
    assert enforcement_torchvision < enforcement_extra

    dependency_docs = (REPO_ROOT / "requirements" / "README.md").read_text(encoding="utf-8")
    assert "#### Hosted ML CI baseline" in dependency_docs
    assert "`TP_CI_ML_LOCKFILE`" in dependency_docs
    assert f"`{GOVERNED_CI_TORCH_PIN}`" in dependency_docs
    assert f"`{GOVERNED_CI_TORCHVISION_PIN}`" in dependency_docs


def test_pypdf_governed_surfaces_require_non_vulnerable_release() -> None:
    ci_input = (REPO_ROOT / "requirements/ci.in").read_text(encoding="utf-8")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    all_lock = (REPO_ROOT / "requirements/all.txt").read_text(encoding="utf-8")
    ci_lock = (REPO_ROOT / "requirements/ci.txt").read_text(encoding="utf-8")
    contributing = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    dependency_adr = (REPO_ROOT / "docs/architecture/ADR-032-dependency-pinning-strategy.md").read_text(encoding="utf-8")

    assert PYPDF_SECURITY_FLOOR in ci_input
    assert f'"{PYPDF_SECURITY_FLOOR}"' in pyproject
    locked_versions = []
    for lock in (all_lock, ci_lock):
        requirements = [
            Requirement(line.strip()) for line in lock.splitlines() if line.strip() and not line.lstrip().startswith("#")
        ]
        pins = [requirement for requirement in requirements if requirement.name.lower() == "pypdf"]
        assert len(pins) == 1
        assert pins[0].url is None and pins[0].marker is None and not pins[0].extras
        specifiers = list(pins[0].specifier)
        assert len(specifiers) == 1 and specifiers[0].operator == "=="
        version = Version(specifiers[0].version)
        assert not version.is_prerelease and not version.is_devrelease and version.local is None
        assert version in Requirement(PYPDF_SECURITY_FLOOR).specifier
        locked_versions.append(version)
    assert locked_versions[0] == locked_versions[1]
    assert Version("6.21.0") not in Requirement(PYPDF_SECURITY_FLOOR).specifier
    assert Version("6.21.1") not in Requirement(PYPDF_SECURITY_FLOOR).specifier
    assert Version("6.21.2") not in Requirement(PYPDF_SECURITY_FLOOR).specifier
    assert Version("6.21.3") not in Requirement(PYPDF_SECURITY_FLOOR).specifier
    assert ">=6.21.4" in contributing
    assert "GHSA-5849-834g-hvw5" in contributing
    assert "`>=6.21.4`" in dependency_adr

    governed_surfaces = "\n".join((ci_input, pyproject, all_lock, ci_lock, contributing, dependency_adr))
    assert "pypdf>=6.13.3" not in governed_surfaces
    assert "pypdf==6.14.2" not in governed_surfaces


@pytest.mark.parametrize(
    "filename",
    ["requirements-lint.txt", "requirements-dev.txt", "requirements/dev.in", "requirements/dev.txt", "requirements/all.txt"],
)
def test_pylint_governed_surfaces_exclude_pickle_cache_code_execution(filename: str) -> None:
    requirements = [
        Requirement(line.split("#", 1)[0].strip())
        for line in (REPO_ROOT / filename).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    ]
    pylint = next(requirement for requirement in requirements if requirement.name.lower() == "pylint")
    assert pylint.url is None and pylint.marker is None and not pylint.extras
    assert Version("4.0.7") not in pylint.specifier
    assert Version("4.0.8") not in pylint.specifier
    assert any(
        specifier.operator in {"==", ">="} and Version(specifier.version) >= Version("4.0.9") for specifier in pylint.specifier
    )


def test_dev_extra_pylint_floor_excludes_pickle_cache_code_execution() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [Requirement(item) for item in pyproject["project"]["optional-dependencies"]["dev"]]
    pylint = next(requirement for requirement in requirements if requirement.name.lower() == "pylint")
    assert Version("4.0.7") not in pylint.specifier
    assert Version("4.0.8") not in pylint.specifier
    assert Version("4.0.9") in pylint.specifier


def test_virtualenv_activation_and_seed_wheel_security_floor() -> None:
    for relative_path in ("requirements/dev.in", "requirements-dev.txt", "requirements/ci.in"):
        assert "virtualenv>=21.14.13,<22" in (REPO_ROOT / relative_path).read_text(encoding="utf-8")

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for extra in ("dev", "ci"):
        requirements = [Requirement(line) for line in pyproject["project"]["optional-dependencies"][extra]]
        virtualenv_requirements = [requirement for requirement in requirements if requirement.name == "virtualenv"]
        assert len(virtualenv_requirements) == 1
        assert Version("21.14.12") not in virtualenv_requirements[0].specifier
        assert Version("21.14.13") in virtualenv_requirements[0].specifier

    for relative_path in ("requirements/all.txt", "requirements/dev.txt", "requirements/ci.txt"):
        pins = [
            Requirement(line)
            for line in (REPO_ROOT / relative_path).read_text(encoding="utf-8").splitlines()
            if line.startswith("virtualenv==")
        ]
        assert len(pins) == 1
        assert Version(next(iter(pins[0].specifier)).version) >= Version("21.14.13")


def test_black_security_pin_is_shared_by_lint_and_generic_development_tools() -> None:
    versions = []
    for relative_path in ("requirements-lint.txt", "requirements/dev.in", "requirements/dev.txt", "requirements/all.txt"):
        declarations = [
            Requirement(line.split("#", 1)[0].strip())
            for line in (REPO_ROOT / relative_path).read_text(encoding="utf-8").splitlines()
            if line.startswith("black==")
        ]
        assert len(declarations) == 1
        pin = next(iter(declarations[0].specifier))
        assert pin.operator == "=="
        version = Version(pin.version)
        assert version >= Version("26.10.1")
        versions.append(version)
    assert len(set(versions)) == 1


def test_filelock_security_floor_covers_scanner_input_and_generic_locks() -> None:
    minimum = Version("4.3.0")
    for filename in ("all.in", "security.in"):
        security_input = (REPO_ROOT / "requirements" / filename).read_text(encoding="utf-8")
        declarations = [Requirement(line.strip()) for line in security_input.splitlines() if line.startswith("filelock")]
        assert len(declarations) == 1, f"{filename} must declare the filelock security floor"
        requirement = declarations[0]
        assert requirement.name == "filelock"
        assert requirement.url is None and requirement.marker is None and not requirement.extras
        for vulnerable in ("4.1.1", "4.2.1", "4.2.4", "4.2.12"):
            assert Version(vulnerable) not in requirement.specifier
        assert minimum in requirement.specifier
        assert any(specifier.operator == ">=" and Version(specifier.version) >= minimum for specifier in requirement.specifier)

    for filename in ("all.txt", "ci.txt", "dev.txt", "security.txt"):
        declarations = [
            Requirement(line.strip())
            for line in (REPO_ROOT / "requirements" / filename).read_text(encoding="utf-8").splitlines()
            if line.startswith("filelock")
        ]
        assert len(declarations) == 1, f"{filename} must pin filelock exactly once"
        requirement = declarations[0]
        assert requirement.name == "filelock"
        assert requirement.url is None and requirement.marker is None and not requirement.extras
        pins = list(requirement.specifier)
        assert len(pins) == 1 and pins[0].operator == "=="
        version = Version(pins[0].version)
        assert not version.is_prerelease and not version.is_devrelease and version.local is None
        assert version >= minimum, f"{filename} must exclude the vulnerable filelock closure"


@pytest.mark.parametrize(
    ("package", "minimum", "rejected", "lockfiles"),
    [
        ("pillow", "13.0.0", "12.3.0", ("all.txt", "base.txt")),
        ("certifi", "2026.10.19", "2026.7.22", ("all.txt", "base.txt", "ci.txt", "security.txt")),
    ],
)
def test_image_and_tls_security_floors_cover_metadata_inputs_and_locks(
    package: str, minimum: str, rejected: str, lockfiles: tuple[str, ...]
) -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declarations = [Requirement(line) for line in project["project"]["dependencies"]]
    input_paths = ["requirements/base.in"]
    if package == "certifi":
        input_paths.append("requirements/security.in")
    for relative_path in input_paths:
        declarations.extend(
            Requirement(line.split("#", 1)[0].strip())
            for line in (REPO_ROOT / relative_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "-"))
        )
    matching = [requirement for requirement in declarations if requirement.name.lower() == package]
    assert len(matching) == 1 + len(input_paths)
    for requirement in matching:
        assert Version(minimum) in requirement.specifier
        assert Version(rejected) not in requirement.specifier

    for filename in lockfiles:
        pins = [
            Requirement(line.strip())
            for line in (REPO_ROOT / "requirements" / filename).read_text(encoding="utf-8").splitlines()
            if line.lower().startswith(f"{package}==")
        ]
        assert len(pins) == 1
        pin = next(iter(pins[0].specifier))
        assert pin.operator == "==" and Version(pin.version) >= Version(minimum)
