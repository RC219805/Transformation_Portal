"""Exercise the ADR-031 workflow's collection and tracked-file scan."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci-quality-firewall.yml"


def _isolation_steps() -> list[dict]:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    return workflow["jobs"]["test-isolation"]["steps"]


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
