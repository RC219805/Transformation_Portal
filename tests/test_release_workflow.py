"""Exercise release identity checks and the hosted publishing guard offline."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]
PKG_INFO = b"Name: transformation-portal\nVersion: 0.8.0\n"
PROJECT = b"[project]\nname='transformation-portal'\nversion='0.8.0'\n"
SOURCE = "transformation_portal-0.8.0"


def test_release_wheel_is_repaired_before_verification_and_installation():
    workflow = yaml.load((ROOT / ".github/workflows/submit-pypi.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["build"]
    assert job["runs-on"] == "ubuntu-24.04"
    steps = job["steps"]
    repair = next(step for step in steps if step.get("id") == "release-metadata")
    smoke = next(step for step in steps if step.get("name") == "Smoke test the installed wheel")
    assert repair["run"].index("auditwheel repair --plat manylinux_2_28_x86_64") < repair["run"].index(
        "check_release_distributions.py"
    )
    assert steps.index(repair) < steps.index(smoke)
    assert "pip install -c requirements/ci.txt -r requirements/base.txt dist/*.whl" in smoke["run"]
    assert '_fpstate.get_fp_state()["register"] != "MXCSR"' in smoke["run"]


def test_codeql_init_and_analyze_share_the_same_action_commit():
    workflow = yaml.load((ROOT / ".github/workflows/codeql.yml").read_text(), Loader=yaml.BaseLoader)
    uses = [
        step["uses"]
        for step in workflow["jobs"]["analyze"]["steps"]
        if step.get("uses", "").startswith("github/codeql-action/")
    ]
    assert len(uses) == 2
    assert {item.split("@")[0] for item in uses} == {"github/codeql-action/init", "github/codeql-action/analyze"}
    assert len({item.split("@")[1] for item in uses}) == 1


@pytest.fixture
def distributions(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_bytes(PROJECT)
    dist = tmp_path / "dist"
    dist.mkdir()
    with ZipFile(dist / f"{SOURCE}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"{SOURCE}.dist-info/METADATA", PKG_INFO)
    return pyproject, dist


def _write_source_archive(path, metadata=PKG_INFO, pyproject=PROJECT, timestamp=1):
    with tarfile.open(path, "w:gz") as archive:
        for filename, content in (("PKG-INFO", metadata), ("pyproject.toml", pyproject)):
            member = tarfile.TarInfo(f"{SOURCE}/{filename}")
            member.size = len(content)
            member.mtime = timestamp
            member.uid = timestamp
            archive.addfile(member, io.BytesIO(content))


def _verify_distributions(pyproject: Path, dist: Path, ref: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "scripts/ci/check_release_distributions.py"),
            "--pyproject",
            str(pyproject),
            "--dist",
            str(dist),
            "--ref",
            ref,
            "--source-date-epoch",
            "1760000000",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_metadata_matches_and_source_archive_is_reproducible(distributions):
    pyproject, dist = distributions
    archive = dist / f"{SOURCE}.tar.gz"
    _write_source_archive(archive, timestamp=1)
    result = _verify_distributions(pyproject, dist, "refs/tags/v0.8.0")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.8.0"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    _write_source_archive(archive, timestamp=2)
    result = _verify_distributions(pyproject, dist, "refs/tags/v0.8.0")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.8.0"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize(
    ("ref", "wheel", "sdist", "source", "error"),
    [
        ("refs/tags/v0.9.0", PKG_INFO, PKG_INFO, PROJECT, "does not match source version"),
        ("refs/heads/main", PKG_INFO.replace(b"0.8.0", b"0.9.0"), PKG_INFO, PROJECT, "wheel metadata"),
        ("refs/heads/main", PKG_INFO, PKG_INFO.replace(b"0.8.0", b"0.9.0"), PROJECT, "source distribution metadata"),
        ("refs/heads/main", PKG_INFO, PKG_INFO, PROJECT.replace(b"0.8.0", b"0.9.0"), "source distribution pyproject"),
    ],
)
def test_release_metadata_rejects_version_mismatch(distributions, ref, wheel, sdist, source, error):
    pyproject, dist = distributions
    with ZipFile(dist / f"{SOURCE}-py3-none-any.whl", "w") as archive:
        archive.writestr(f"{SOURCE}.dist-info/METADATA", wheel)
    _write_source_archive(dist / f"{SOURCE}.tar.gz", metadata=sdist, pyproject=source)
    result = _verify_distributions(pyproject, dist, ref)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize(
    ("status", "existing", "upload_needed"),
    [
        (404, (), True),
        (200, ("package.whl",), True),
        (200, ("package.whl", "package.tar.gz"), False),
        (200, ("conflict",), None),
        (200, (), None),
        (502, (), None),
    ],
)
def test_publish_workflow_checks_existing_bytes_before_upload(tmp_path, monkeypatch, status, existing, upload_needed):
    workflow = yaml.load((ROOT / ".github/workflows/submit-pypi.yml").read_text(), Loader=yaml.BaseLoader)
    source_steps = []
    for job_name, host in (("pypi", "https://pypi.org"), ("test-pypi", "https://test.pypi.org")):
        steps = workflow["jobs"][job_name]["steps"]
        guard, publish = steps[-2:]
        assert guard["env"]["RELEASE_INDEX"] == host
        assert publish["if"] == "steps.existing-files.outputs.upload-needed == 'true'"
        assert "skip-existing" not in publish.get("with", {})
        source_steps.append(guard["run"])
    assert source_steps[0] == source_steps[1]
    python_source = "\n".join(source_steps[0].splitlines()[1:-1])

    monkeypatch.chdir(tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    digest = hashlib.sha256(b"controlled file bytes").hexdigest()
    filenames = {"package.whl", "package.tar.gz"}
    for filename in filenames:
        (dist / filename).write_bytes(b"controlled file bytes")
    index = "https://pypi.org"
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["-", index, "0.8.0"])

    class Response(io.BytesIO):
        def geturl(self):
            return f"{index}/pypi/transformation-portal/0.8.0/json"

    def fake_urlopen(url, timeout):
        assert url == f"{index}/pypi/transformation-portal/0.8.0/json"
        if status != 200:
            raise urllib.error.HTTPError(url, status, "", {}, None)
        data = [
            {
                "filename": "package.whl" if name == "conflict" else name,
                "digests": {"sha256": "0" * 64 if name == "conflict" else digest},
            }
            for name in existing
        ]
        return Response(json.dumps({"urls": data}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    if upload_needed is None:
        with pytest.raises((SystemExit, urllib.error.HTTPError)):
            exec(python_source, {})
        assert not output.exists()
        assert {path.name for path in dist.iterdir()} == filenames
    else:
        exec(python_source, {})
        assert output.read_text() == f"upload-needed={str(upload_needed).lower()}\n"
        assert {path.name for path in dist.iterdir()} == filenames - set(existing)
