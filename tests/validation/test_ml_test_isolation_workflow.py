"""Exercise the ADR-031 workflow's collection and tracked-file scan."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci-quality-firewall.yml"
FRONTDOOR_PATH = WORKFLOW_PATH.with_name("frontdoor-deployment-gate.yml")


def _isolation_steps() -> list[dict]:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    return workflow["jobs"]["test-isolation"]["steps"]


@pytest.mark.parametrize(("workflow", "with_optional_ml"), [("isolation", False), ("frontdoor", False), ("isolation", True)])
def test_core_install_uses_setup_python_before_make(tmp_path: Path, workflow: str, with_optional_ml: bool):
    if workflow == "isolation":
        steps = _isolation_steps()
    else:
        steps = yaml.safe_load(FRONTDOOR_PATH.read_text(encoding="utf-8"))["jobs"]["gate"]["steps"]
    setup = next(step for step in steps if "actions/setup-python@" in step.get("uses", ""))
    install = next(step for step in steps if "make install-core" in step.get("run", ""))
    assert install["env"]["SELECTED_PYTHON"] == "${{ steps." + setup["id"] + ".outputs.python-path }}"
    assert steps.index(setup) < steps.index(install)

    setup_dir = tmp_path / "scripts" / "setup"
    setup_dir.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "scripts/setup/resolve_python_311.sh", setup_dir)
    shutil.copy2(PROJECT_ROOT / "Makefile", tmp_path)
    selected = tmp_path / "selected"
    selected.mkdir()
    newer = tmp_path / "newer"
    newer.mkdir()
    selected_python = selected / "python"
    selected_python.write_text('#!/bin/sh\nexec "$TP_TEST_PYTHON" -m venv --without-pip "$3"\n')
    selected_python.chmod(0o700)
    newer_python = newer / "python3.99"
    newer_python.write_text('#!/bin/sh\nif [ "$1" = "-I" ]; then exit 0; fi\necho "Wrong bootstrap Python"\nexit 90\n')
    newer_python.chmod(0o700)
    fake_make = selected / "make"
    fake_make.write_text("""#!/bin/sh
set -eu
test "$1" = install-core
"$TP_TEST_MAKE" venv
.venv/bin/python -I -c 'import os, site; from pathlib import Path
root = Path(site.getsitepackages()[0])
(root / "pip.py").write_text("")
if os.environ["TP_TEST_OPTIONAL_ML"]:
    (root / "torch.py").write_text("")
'
""")
    fake_make.chmod(0o700)
    actual_make = shutil.which("make")
    assert actual_make is not None
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    result = subprocess.run(
        ["bash", "-e", "-c", install["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": os.pathsep.join((str(selected), str(newer), os.environ["PATH"])),
            "SELECTED_PYTHON": str(selected_python),
            "EXPECTED_PYTHON_VERSION": version,
            "CORE_PYTHON_VERSION": version,
            "TP_TEST_PYTHON": sys.executable,
            "TP_TEST_MAKE": actual_make,
            "TP_TEST_OPTIONAL_ML": "1" if with_optional_ml else "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == int(with_optional_ml), result.stdout + result.stderr
    assert str(tmp_path / ".venv" / "bin" / "python") in result.stdout
    if with_optional_ml:
        assert "Optional ML modules available in core isolation: torch" in result.stderr


@pytest.mark.parametrize(
    ("source", "expected_exit"),
    [
        ("def test_core():\n    pass\n", pytest.ExitCode.OK),
        ("import pytest\n@pytest.mark.ml\ndef test_ml():\n    pass\n", pytest.ExitCode.NO_TESTS_COLLECTED),
        ("import sys\nsys.modules['numpy'] = None\nimport numpy\n", pytest.ExitCode.INTERRUPTED),
        ("import sys\nsys.modules['torch'] = None\nimport torch\n", pytest.ExitCode.INTERRUPTED),
    ],
    ids=("nonempty-core", "all-deselected", "missing-core-dependency", "unguarded-ml-import"),
)
def test_isolation_workflow_requires_successful_nonempty_collection(tmp_path: Path, source: str, expected_exit: int):
    steps = _isolation_steps()
    collection = next(step for step in steps if "--collect-only" in step.get("run", ""))
    assert not collection.get("continue-on-error")
    assert any("make install-core" in step.get("run", "") for step in steps[: steps.index(collection)])

    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    python_shim = venv_bin / "python"
    python_shim.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python_shim.chmod(0o700)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = ml: optional ML\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_fixture.py").write_text(source, encoding="utf-8")

    result = subprocess.run(
        ["bash", "-e", "-c", collection["run"]],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": "", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_exit, result.stdout + result.stderr


def test_workflow_scans_tracked_tests_with_a_clean_index(tmp_path: Path):
    scanner = next(step["run"] for step in _isolation_steps() if "check_ml_test_isolation.sh" in step.get("run", ""))
    (tmp_path / "scripts").symlink_to(PROJECT_ROOT / "scripts", target_is_directory=True)

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True)

    git("init", "-q")
    tests_dir = tmp_path / "tests" / "nested path"
    tests_dir.mkdir(parents=True)
    tracked_file = tests_dir / "test_tracked.py"
    tracked_file.write_text(
        "@unittest.mock.patch(target='transformers.AutoModel')\ndef test_mock():\n    pass\n", encoding="utf-8"
    )
    fixture_file = tests_dir / "test_fixture_source.py"
    fixture_file.write_text("FIXTURE = \"@patch('torch.some_function')\"\n", encoding="utf-8")
    git("add", "--", str(tracked_file), str(fixture_file))
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "Fixture",
    )
    assert git("status", "--short", "--untracked-files=no").stdout == ""

    # The hook's default scope stays staged-only. The CI mode finds the violation in the clean checkout.
    hook_result = subprocess.run(
        ["bash", "scripts/check_ml_test_isolation.sh"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert hook_result.returncode == 0, hook_result.stdout + hook_result.stderr
    ci_result = subprocess.run(["bash", "-e", "-c", scanner], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert ci_result.returncode == 1
    assert "ML mock without import guard" in ci_result.stdout
    assert "tests/nested path/test_tracked.py" in ci_result.stdout
    assert "ERROR: 1 ML test isolation violation(s) detected" in ci_result.stdout


@pytest.mark.parametrize(
    ("guarded_source", "violation_lines"),
    [
        ("", ["    @patch('transformers.AutoModel')", "@patch('transformers.AutoModel')"]),
        ("pytest.importorskip('transformers')", []),
        ("pytest.importorskip('torch')", ["    @patch('transformers.AutoModel')", "@patch('transformers.AutoModel')"]),
        ("pytestmark = pytest.mark.skipif(not HAS_ML_DEPS, reason='optional')", []),
    ],
    ids=("class-and-sibling-scope", "matching-module-importorskip", "wrong-dependency", "module-mark"),
)
def test_ml_mock_guard_applies_only_to_its_scope_and_dependency(
    tmp_path: Path, guarded_source: str, violation_lines: list[str]
):
    (tmp_path / "scripts").symlink_to(PROJECT_ROOT / "scripts", target_is_directory=True)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    source = dedent("""
        import pytest
        from unittest.mock import patch

        try:
            import transformers
            HAS_ML_DEPS = True
        except ImportError:
            HAS_ML_DEPS = False

        {guarded_source}

        @pytest.mark.skipif(not HAS_ML_DEPS, reason='optional')
        class TestGuarded:
            @patch("transformers.AutoModel")
            def test_guarded(self, mock_model):
                pass

        class TestMixed:
            @pytest.mark.skip(reason='individual guard')
            @patch("transformers.AutoModel")
            def test_guarded(self, mock_model):
                pass

            @patch('transformers.AutoModel')
            async def test_unguarded(self, mock_model):
                pass

        @patch('transformers.AutoModel')
        def test_guard_inside_body_is_too_late(mock_model):
            pytest.importorskip('transformers')
        """).format(guarded_source=guarded_source)
    path = tests_dir / "test_mixed.py"
    path.write_text(source, encoding="utf-8")
    subprocess.run(["git", "add", "--", str(path)], cwd=tmp_path, check=True)
    result = subprocess.run(
        ["bash", "scripts/check_ml_test_isolation.sh", "--tracked"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == int(bool(violation_lines)), result.stdout + result.stderr
    expected = [f"  Line {source.splitlines().index(line) + 1}: transformers" for line in violation_lines]
    assert [line for line in result.stdout.splitlines() if line.startswith("  Line ")] == expected


def test_local_ml_mock_hook_checks_staged_bytes(tmp_path: Path):
    (tmp_path / "scripts").symlink_to(PROJECT_ROOT / "scripts", target_is_directory=True)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    source = "import pytest\nfrom unittest.mock import patch\n@patch('torch.example')\ndef test_unguarded(mock): pass\n"
    path = tests_dir / "test_staged.py"
    path.write_text(source)
    subprocess.run(["git", "add", "--", str(path)], cwd=tmp_path, check=True)
    path.write_text("pytestmark = pytest.mark.skip\n" + source)
    result = subprocess.run(
        ["bash", "scripts/check_ml_test_isolation.sh"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "  Line 3: torch" in result.stdout
