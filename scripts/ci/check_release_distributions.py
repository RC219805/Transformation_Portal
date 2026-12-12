#!/usr/bin/env python3
"""Verify release identity and normalize source-archive metadata for rebuilds."""

from __future__ import annotations

import argparse
import gzip
import tarfile
import tomllib
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

PROJECT_NAME = "transformation-portal"


def _verify_metadata(raw: bytes, version: Version, label: str) -> None:
    metadata = BytesParser(policy=policy.default).parsebytes(raw, headersonly=True)
    names = metadata.get_all("Name", [])
    versions = metadata.get_all("Version", [])
    if len(names) != 1 or len(versions) != 1:
        raise ValueError(f"{label} must declare exactly one Name and Version")
    if canonicalize_name(names[0]) != PROJECT_NAME or str(versions[0]) != str(version):
        raise ValueError(f"{label} does not identify {PROJECT_NAME} {version}")


def _verify_pyproject(raw: bytes, version: Version) -> None:
    project = tomllib.loads(raw.decode("utf-8"))["project"]
    if canonicalize_name(project["name"]) != PROJECT_NAME or Version(project["version"]) != version:
        raise ValueError(f"source distribution pyproject.toml does not identify {PROJECT_NAME} {version}")


def _check_and_normalize_sdist(path: Path, version: Version, epoch: int) -> None:
    with tarfile.open(path, "r:gz") as source:
        members = sorted(source.getmembers(), key=lambda member: member.name)
        names = {member.name for member in members}
        root = path.name.removesuffix(".tar.gz")
        if len(names) != len(members) or any(
            member.name != root and not member.name.startswith(f"{root}/") for member in members
        ):
            raise ValueError("source distribution has duplicate or unexpected paths")

        metadata = source.extractfile(f"{root}/PKG-INFO")
        pyproject = source.extractfile(f"{root}/pyproject.toml")
        if metadata is None or pyproject is None:
            raise ValueError("source distribution is missing metadata files")
        with metadata, pyproject:
            _verify_metadata(metadata.read(), version, "source distribution metadata")
            _verify_pyproject(pyproject.read(), version)

        # Setuptools records the checkout's filesystem times and runner identity
        # in its tarball. Normalize them before hashing or uploading.
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                with gzip.GzipFile(filename="", fileobj=temp, mode="wb", mtime=epoch) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|") as normalized:
                        for member in members:
                            if not (member.isfile() or member.isdir()):
                                raise ValueError(f"unsupported source archive member {member.name}")
                            data = source.extractfile(member) if member.isfile() else None
                            member.mtime = epoch
                            member.uid = member.gid = 0
                            member.uname = member.gname = ""
                            member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
                            member.pax_headers = {}
                            normalized.addfile(member, data)
                temp.close()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)


def verify_distributions(pyproject: Path, dist: Path, ref: str, epoch: int) -> Version:
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    version = Version(project["version"])
    if canonicalize_name(project["name"]) != PROJECT_NAME:
        raise ValueError(f"checkout does not identify {PROJECT_NAME}")
    if ref.startswith("refs/tags/v") and ref != f"refs/tags/v{version}":
        raise ValueError(f"{ref.removeprefix('refs/tags/')} does not match source version {version}")

    files = list(dist.iterdir())
    wheels = [path for path in files if path.suffix == ".whl"]
    sdists = [path for path in files if path.name.endswith(".tar.gz")]
    if (
        len(files) != 2
        or len(wheels) != 1
        or len(sdists) != 1
        or any(path.is_symlink() or not path.is_file() for path in files)
    ):
        raise ValueError("expected exactly one wheel and one source archive")

    wheel_name, wheel_version, _, _ = parse_wheel_filename(wheels[0].name)
    sdist_name, sdist_version = parse_sdist_filename(sdists[0].name)
    if (wheel_name, str(wheel_version)) != (PROJECT_NAME, str(version)) or (sdist_name, str(sdist_version)) != (
        PROJECT_NAME,
        str(version),
    ):
        raise ValueError("distribution filenames do not match source package and version")

    with ZipFile(wheels[0]) as archive:
        metadata = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("wheel must have exactly one metadata file")
        _verify_metadata(archive.read(metadata[0]), version, "wheel metadata")
    _check_and_normalize_sdist(sdists[0], version, epoch)
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--source-date-epoch", type=int, required=True)
    args = parser.parse_args()
    try:
        version = verify_distributions(args.pyproject, args.dist, args.ref, args.source_date_epoch)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        parser.exit(1, f"Invalid release distributions: {exc}\n")
    print(version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
