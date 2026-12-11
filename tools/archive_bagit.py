#!/usr/bin/env python3
"""Deterministic BagIt build/validate tool for archive governance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import unicodedata
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from archive_governance_common import atomic_write_text, deterministic_json_dumps

EXIT_SUCCESS = 0
EXIT_INPUT_ERROR = 2
EXIT_BUILD_ERROR = 3
EXIT_VALIDATE_ERROR = 4

READ_CHUNK_BYTES = 1024 * 1024

# Tag files the tag manifest has to cover; without them an emptied tag manifest hides any edit to
# the bag declaration, bag-info.txt or the payload manifest.
REQUIRED_TAG_MANIFEST_ENTRIES = ("bagit.txt", "bag-info.txt", "manifest-sha256.txt")
PAYLOAD_MANIFEST_NAME = "manifest-sha256.txt"
TAG_MANIFEST_NAME = "tagmanifest-sha256.txt"
BAG_BUILD_STAGING_NAME = ".tp-bag-build"
BAGIT_VERSION_LINE_RE = re.compile(r"BagIt-Version: (\d+\.\d+)")
BAGIT_ENCODING_LINE_RE = re.compile(r"Tag-File-Character-Encoding: UTF-8", re.IGNORECASE)
PAYLOAD_OXUM_RE = re.compile(r"(\d+)\.(\d+)")
MANIFEST_PATH_ESCAPES = str.maketrans({"%": "%25", "\r": "%0D", "\n": "%0A"})
MANIFEST_PATH_ESCAPE_RE = re.compile(r"%25|%0[ad]", re.IGNORECASE)


def _materialize_relpath(relpath: str) -> tuple[Path | None, str]:
    if "\x00" in relpath:
        return None, "invalid_relpath_nul"

    normalized_raw = relpath.replace("\\", "/")
    if not normalized_raw or normalized_raw == ".":
        return None, "invalid_relpath_empty"
    if normalized_raw.startswith("/"):
        return None, "invalid_relpath_anchored"

    normalized = normalized_raw.lstrip("/")
    if not normalized or normalized == ".":
        return None, "invalid_relpath_empty"

    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts:
        return None, "invalid_relpath_empty"
    if any(part == ".." for part in parts):
        return None, "invalid_relpath_parent_ref"

    first = parts[0]
    if len(first) >= 2 and first[0].isalpha() and first[1] == ":":
        return None, "invalid_relpath_drive_spec"

    candidate = Path(*parts)
    if candidate.is_absolute() or getattr(candidate, "drive", ""):
        return None, "invalid_relpath_anchored"

    return candidate, ""


def _check_symlink_components(root: Path, rel_path_obj: Path) -> str:
    current = root
    for part in rel_path_obj.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            return ""
        except PermissionError:
            return "permission_denied"
        except OSError:
            return "stat_failed"

        if stat.S_ISLNK(mode):
            return "symlink_skipped"
    return ""


def _resolves_within_root(root: Path, candidate: Path) -> bool:
    try:
        root_resolved = root.resolve(strict=False)
        candidate_resolved = candidate.resolve(strict=False)
    except OSError:
        return True

    try:
        candidate_resolved.relative_to(root_resolved)
    except ValueError:
        return False
    return True


def _sha256_for_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Manifest line {line_number} must be object")
            entries.append(payload)
    return entries


def _derive_bagging_date(entries: list[dict[str, Any]]) -> str:
    """Derive deterministic bagging date from manifest timestamps."""

    candidates: list[datetime] = []
    for entry in entries:
        for field in ("modified_utc", "created_utc", "accessed_utc"):
            value = entry.get(field)
            if not isinstance(value, str) or not value:
                continue
            normalized = value.replace("Z", "+00:00")
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            else:
                parsed = parsed.astimezone(UTC)
            candidates.append(parsed)

    if not candidates:
        return "1970-01-01"

    return max(candidates).date().isoformat()


def _write_manifest_file(path: Path, rows: list[tuple[str, str]], *, escape_paths: bool) -> None:
    if escape_paths:
        rows = [(digest, relpath.translate(MANIFEST_PATH_ESCAPES)) for digest, relpath in rows]
    content = "".join(f"{digest}  {relpath}\n" for digest, relpath in rows)
    atomic_write_text(path, content)


def _parse_manifest_file(path: Path, *, escape_paths: bool) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = line.removesuffix("\n")
            if not record:
                continue
            try:
                digest, relpath = record.split(maxsplit=1)
            except ValueError as exc:
                raise ValueError(f"Invalid manifest line {line_number} in {path.name}: {record!r}") from exc
            if escape_paths:
                relpath = MANIFEST_PATH_ESCAPE_RE.sub(lambda match: unquote(match.group()), relpath)
            rows.append((digest, relpath))
    return rows


def _bag_path_key(relpath_obj: Path) -> str:
    """Comparable bag-relative path; NFC so HFS+-style decomposed names still match manifest rows."""
    return unicodedata.normalize("NFC", relpath_obj.as_posix())


def _read_bagit_version(bagit_path: Path) -> str | None:
    try:
        lines = bagit_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if len(lines) != 2 or BAGIT_ENCODING_LINE_RE.fullmatch(lines[1]) is None:
        return None
    version = BAGIT_VERSION_LINE_RE.fullmatch(lines[0])
    return version.group(1) if version else None


def _read_payload_oxum_values(bag_info_path: Path) -> list[str] | None:
    """Return every declared Payload-Oxum value, or None when bag-info.txt cannot be read."""
    try:
        lines = bag_info_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    values: list[str] = []
    for line in lines:
        label, separator, value = line.partition(":")
        if separator and label.strip().lower() == "payload-oxum":
            values.append(value.strip())
    return values


def _scan_payload_directory(bag_dir: Path) -> tuple[set[str], int, int]:
    """Return every entry under data/ plus the octet and file totals of its regular files.

    Symlinks are never followed: a symlinked file or directory is reported as one entry so it
    cannot keep unlisted content out of the completeness check. Two on-disk names that differ only
    in Unicode normalization form share one comparison key, and a manifest row can only stand for
    one of them, so the second one is reported under its raw (non-NFC) name and stays unlisted.
    """
    present: set[str] = set()
    raw_by_key: dict[str, str] = {}
    octets = 0
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(bag_dir / "data", followlinks=False):
        base = Path(dirpath)
        symlinked_dirs = [name for name in dirnames if (base / name).is_symlink()]
        for name in [*filenames, *symlinked_dirs]:
            entry = base / name
            raw = entry.relative_to(bag_dir).as_posix()
            key = _bag_path_key(entry.relative_to(bag_dir))
            if key in raw_by_key:
                present.add(raw if raw != key else raw_by_key[key])
            else:
                raw_by_key[key] = raw
                present.add(key)
            try:
                entry_stat = entry.lstat()
            except OSError:
                continue
            if stat.S_ISREG(entry_stat.st_mode):
                octets += int(entry_stat.st_size)
                file_count += 1
    return present, octets, file_count


def _bagit_validate_with_library(bag_dir: Path) -> tuple[bool, str | None]:
    try:
        import bagit  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        return False, f"bagit library unavailable: {exc}"

    try:
        bag = bagit.Bag(str(bag_dir))
        valid = bool(bag.validate())
        return valid, None if valid else "bagit library reported invalid bag"
    except Exception as exc:  # pragma: no cover - optional dependency path
        return False, str(exc)


def _empty_bag_destination(path: Path) -> os.stat_result | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(metadata.st_mode):
        raise NotADirectoryError(f"bag_dir is not a directory: {path}")
    if any(path.iterdir()):
        raise OSError(f"bag_dir must be empty before build: {path}")
    return metadata


def _has_inode(path: Path, expected: os.stat_result) -> bool:
    try:
        return os.path.samestat(path.lstat(), expected)
    except FileNotFoundError:
        return False


@contextmanager
def _staged_bag_directory(target: Path, expected: os.stat_result | None) -> Iterator[Path]:
    if expected is None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".tp-bag-", dir=target.parent) as staging:
            staged_bag = Path(staging) / "bag"
            staged_bag.mkdir()
            yield staged_bag
        return

    # An exclusive, fixed child serializes builders without replacing the
    # operator's directory or changing its ownership and access rules.
    staged_bag = target / BAG_BUILD_STAGING_NAME
    staged_bag.mkdir(mode=0o700)
    staged_inode = staged_bag.lstat()
    try:
        if not _has_inode(target, expected) or set(target.iterdir()) != {staged_bag}:
            raise OSError(f"bag_dir changed during build: {target}")
        yield staged_bag
    finally:
        if _has_inode(staged_bag, staged_inode):
            shutil.rmtree(staged_bag)


def _publish_bag_into_existing(target: Path, staged: Path, expected: os.stat_result) -> None:
    if not _has_inode(target, expected) or set(target.iterdir()) != {staged}:
        raise OSError(f"bag_dir changed during build: {target}")

    def remove_reservation(path: Path, metadata: os.stat_result) -> None:
        if _has_inode(path, metadata):
            if stat.S_ISDIR(metadata.st_mode):
                path.rmdir()
            else:
                path.unlink()

    def restage_entry(path: Path, original: Path, metadata: os.stat_result) -> None:
        if _has_inode(path, metadata):
            path.rename(original)

    names = ("data", "bag-info.txt", PAYLOAD_MANIFEST_NAME, TAG_MANIFEST_NAME)
    published: dict[Path, os.stat_result] = {}
    with ExitStack() as rollback:
        for name in names:
            if not _has_inode(target, expected) or set(target.iterdir()) != {staged, *published}:
                raise OSError(f"bag_dir changed during build: {target}")
            source = staged / name
            destination = target / name
            directory = stat.S_ISDIR(source.lstat().st_mode)
            if directory and os.name != "posix":
                # Windows directory rename already rejects an existing target.
                source.rename(destination)
            else:
                if directory:
                    destination.mkdir(mode=0o700)
                    reservation = destination.lstat()
                else:
                    with destination.open("xb") as reserved_file:
                        reservation = os.fstat(reserved_file.fileno())
                rollback.callback(remove_reservation, destination, reservation)
                if not _has_inode(destination, reservation):
                    raise OSError(f"bag_dir entry changed during build: {destination}")
                source.replace(destination)
            entry = destination.lstat()
            rollback.callback(restage_entry, destination, source, entry)
            published[destination] = entry

        # Rename the declaration last. The fixed staging directory serializes
        # builders; an unrelated writer must not modify the directory during commit.
        if (
            not _has_inode(target, expected)
            or set(target.iterdir()) != {staged, *published}
            or any(not _has_inode(path, metadata) for path, metadata in published.items())
        ):
            raise OSError(f"bag_dir changed during build: {target}")
        (staged / "bagit.txt").rename(target / "bagit.txt")
        rollback.pop_all()


def _build_bag(
    *,
    manifest_path: Path,
    archive_root: Path,
    bag_dir: Path,
    report_json: Path | None,
    source_organization: str,
    validate_with_bagit_python: bool,
) -> int:
    try:
        entries = _load_manifest(manifest_path)
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    payload_entries = [entry for entry in entries if str(entry.get("hash_status") or "") == "ok"]
    payload_entries = sorted(payload_entries, key=lambda row: str(row.get("relpath") or ""))

    try:
        # Resolve the publication location for "." and other relative targets
        # without changing the operator-supplied paths in the build report.
        target = bag_dir.resolve() if bag_dir.name in {"", ".."} else bag_dir.parent.resolve() / bag_dir.name
        expected = _empty_bag_destination(target)
        with _staged_bag_directory(target, expected) as staged_bag:
            report_payload = _populate_bag(
                bag_dir=staged_bag,
                archive_root=archive_root,
                payload_entries=payload_entries,
                source_organization=source_organization,
                validate_with_bagit_python=validate_with_bagit_python,
            )
            if report_payload is None:
                return EXIT_BUILD_ERROR
            if expected is not None:
                _publish_bag_into_existing(target, staged_bag, expected)
            else:
                if _empty_bag_destination(target) is not None:
                    raise OSError(f"bag_dir changed during build: {target}")
                # A rename cannot replace a completed bag.
                staged_bag.rename(target)

        if report_json is not None:
            report_payload.update(
                schema_version="tp.archive.bagit.build_report.v1",
                bag_dir=str(bag_dir),
                source_manifest=str(manifest_path),
                archive_root=str(archive_root),
                payload_manifest=str(bag_dir / PAYLOAD_MANIFEST_NAME),
                tag_manifest=str(bag_dir / TAG_MANIFEST_NAME),
            )
            atomic_write_text(report_json, deterministic_json_dumps(report_payload, pretty=True) + "\n")
    except OSError as exc:
        print(f"Build error: {exc}", file=sys.stderr)
        return EXIT_BUILD_ERROR

    print(f"Built deterministic bag at {bag_dir}")
    if report_json is not None:
        print(f"Wrote build report to {report_json}")
    return EXIT_SUCCESS


def _populate_bag(
    *,
    bag_dir: Path,
    archive_root: Path,
    payload_entries: list[dict[str, Any]],
    source_organization: str,
    validate_with_bagit_python: bool,
) -> dict[str, Any] | None:
    data_dir = bag_dir / "data"
    data_dir.mkdir(parents=False, exist_ok=False)
    archive_root_resolved = archive_root.resolve(strict=False)
    bagging_date = _derive_bagging_date(payload_entries)

    payload_digests: dict[str, str] = {}
    payload_bytes = 0

    for entry in payload_entries:
        relpath = str(entry.get("relpath") or "")
        expected_sha = str(entry.get("sha256") or "")
        relpath_obj, relpath_error = _materialize_relpath(relpath)
        if relpath_obj is None:
            print(f"Build error: invalid relpath for relpath={relpath}: {relpath_error}", file=sys.stderr)
            return None

        symlink_component_error = _check_symlink_components(archive_root, relpath_obj)
        if symlink_component_error:
            print(
                f"Build error: source payload rejected for relpath={relpath}: {symlink_component_error}",
                file=sys.stderr,
            )
            return None

        source_path = archive_root / relpath_obj
        destination = data_dir / relpath_obj
        if not _resolves_within_root(data_dir, destination):
            print(f"Build error: destination escapes bag data directory for relpath={relpath}", file=sys.stderr)
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)

        try:
            source_resolved = source_path.resolve(strict=True)
        except FileNotFoundError:
            print(f"Build error: source payload missing for relpath={relpath}", file=sys.stderr)
            return None
        except PermissionError:
            print(f"Build error: source payload unreadable for relpath={relpath}", file=sys.stderr)
            return None
        except OSError:
            print(f"Build error: source payload stat failed for relpath={relpath}", file=sys.stderr)
            return None

        if source_path.is_symlink():
            print(f"Build error: source payload symlink not allowed for relpath={relpath}", file=sys.stderr)
            return None
        if not source_resolved.is_file():
            print(f"Build error: source payload missing for relpath={relpath}", file=sys.stderr)
            return None
        try:
            source_resolved.relative_to(archive_root_resolved)
        except ValueError:
            print(f"Build error: source payload outside archive_root for relpath={relpath}", file=sys.stderr)
            return None

        bag_relpath = f"data/{relpath_obj.as_posix()}"
        observed_sha = payload_digests.get(bag_relpath)
        already_copied = observed_sha is not None
        if observed_sha is None:
            shutil.copy2(source_resolved, destination)
            observed_sha = _sha256_for_path(destination)
        if expected_sha and observed_sha != expected_sha:
            print(
                f"Build error: sha256 mismatch after copy for relpath={relpath}: expected={expected_sha} observed={observed_sha}",
                file=sys.stderr,
            )
            return None
        if already_copied:
            continue

        payload_bytes += int(destination.stat().st_size)
        payload_digests[bag_relpath] = observed_sha

    manifest_rows = [(digest, relpath) for relpath, digest in payload_digests.items()]
    copied_files = len(manifest_rows)
    bagit_path = bag_dir / "bagit.txt"
    bag_info_path = bag_dir / "bag-info.txt"
    payload_manifest_path = bag_dir / PAYLOAD_MANIFEST_NAME
    tag_manifest_path = bag_dir / TAG_MANIFEST_NAME

    # BagIt 1.0 defines escaping for filenames that span manifest lines. Keep 0.97 for
    # bags with the existing unescaped format, including legacy literal percent signs.
    escape_paths = any("\r" in relpath or "\n" in relpath for _, relpath in manifest_rows)
    bagit_version = "1.0" if escape_paths else "0.97"
    atomic_write_text(bagit_path, f"BagIt-Version: {bagit_version}\nTag-File-Character-Encoding: UTF-8\n")

    payload_oxum = f"{payload_bytes}.{copied_files}"
    bag_info = "".join(
        [
            f"Source-Organization: {source_organization}\n",
            f"Bagging-Date: {bagging_date}\n",
            f"Payload-Oxum: {payload_oxum}\n",
        ]
    )
    atomic_write_text(bag_info_path, bag_info)
    _write_manifest_file(payload_manifest_path, manifest_rows, escape_paths=escape_paths)

    tag_rows = [
        (_sha256_for_path(bagit_path), "bagit.txt"),
        (_sha256_for_path(bag_info_path), "bag-info.txt"),
        (_sha256_for_path(payload_manifest_path), PAYLOAD_MANIFEST_NAME),
    ]
    _write_manifest_file(tag_manifest_path, tag_rows, escape_paths=escape_paths)

    library_validation: dict[str, Any] | None = None
    if validate_with_bagit_python:
        valid, message = _bagit_validate_with_library(bag_dir)
        library_validation = {
            "requested": True,
            "valid": valid,
            "message": message,
        }
        if not valid:
            print(f"Build error: bagit-python validation failed: {message}", file=sys.stderr)
            return None

    report_payload: dict[str, Any] = {
        "copied_files": copied_files,
        "payload_bytes": payload_bytes,
        "payload_oxum": payload_oxum,
    }
    if library_validation is not None:
        report_payload["bagit_python_validation"] = library_validation

    return report_payload


def _validate_bag(
    *,
    bag_dir: Path,
    report_json: Path,
    validate_with_bagit_python: bool,
) -> int:
    bagit_path = bag_dir / "bagit.txt"
    bag_info_path = bag_dir / "bag-info.txt"
    payload_manifest_path = bag_dir / PAYLOAD_MANIFEST_NAME
    tag_manifest_path = bag_dir / TAG_MANIFEST_NAME

    missing_required = [
        str(path) for path in (bagit_path, bag_info_path, payload_manifest_path, tag_manifest_path) if not path.exists()
    ]
    if missing_required:
        report_payload = {
            "schema_version": "tp.archive.bagit.validation_report.v1",
            "bag_dir": str(bag_dir),
            "valid": False,
            "missing_required": missing_required,
        }
        atomic_write_text(report_json, deterministic_json_dumps(report_payload, pretty=True) + "\n")
        print("Validation failed: required BagIt files missing", file=sys.stderr)
        return EXIT_VALIDATE_ERROR

    mismatches: list[dict[str, Any]] = []
    bagit_version = _read_bagit_version(bagit_path)
    escape_paths = bagit_version is not None and bagit_version.startswith("1.")

    try:
        payload_rows = _parse_manifest_file(payload_manifest_path, escape_paths=escape_paths)
        tag_rows = _parse_manifest_file(tag_manifest_path, escape_paths=escape_paths)
    except ValueError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return EXIT_VALIDATE_ERROR

    def _validate_rows(scope: str, rows: list[tuple[str, str]]) -> set[str]:
        listed: set[str] = set()
        for expected_sha, relpath in rows:
            relpath_obj, relpath_error = _materialize_relpath(relpath)
            if relpath_obj is None:
                mismatches.append({"scope": scope, "path": relpath, "issue": relpath_error})
                continue
            listed.add(_bag_path_key(relpath_obj))

            symlink_component_error = _check_symlink_components(bag_dir, relpath_obj)
            if symlink_component_error:
                mismatches.append({"scope": scope, "path": relpath, "issue": symlink_component_error})
                continue

            target = bag_dir / relpath_obj
            if not _resolves_within_root(bag_dir, target):
                mismatches.append({"scope": scope, "path": relpath, "issue": "outside_bag_root"})
                continue

            if not target.exists() or not target.is_file():
                mismatches.append({"scope": scope, "path": relpath, "issue": "missing"})
                continue
            if target.is_symlink():
                mismatches.append({"scope": scope, "path": relpath, "issue": "symlink_skipped"})
                continue

            observed_sha = _sha256_for_path(target)
            if observed_sha != expected_sha:
                mismatches.append(
                    {
                        "scope": scope,
                        "path": relpath,
                        "issue": "sha256_mismatch",
                        "expected": expected_sha,
                        "observed": observed_sha,
                    }
                )
        return listed

    listed_payload = _validate_rows("payload", payload_rows)
    listed_tags = _validate_rows("tag", tag_rows)

    # Rows only prove that what is listed still matches. The checks below prove that nothing else
    # is in the payload, that the tag manifest covers the files the rows depend on, and that the
    # declared payload totals still hold.
    if bagit_version is None:
        mismatches.append({"scope": "tag", "path": "bagit.txt", "issue": "invalid_bag_declaration"})

    for required_tag in REQUIRED_TAG_MANIFEST_ENTRIES:
        if required_tag not in listed_tags:
            mismatches.append({"scope": "tag", "path": required_tag, "issue": "missing_from_tag_manifest"})

    present_payload, payload_octets, payload_file_count = _scan_payload_directory(bag_dir)
    for unlisted in sorted(present_payload - listed_payload):
        mismatches.append({"scope": "payload", "path": unlisted, "issue": "unlisted_payload"})

    declared_oxum_values = _read_payload_oxum_values(bag_info_path)
    if declared_oxum_values is None:
        mismatches.append({"scope": "tag", "path": "bag-info.txt", "issue": "unreadable"})
    elif declared_oxum_values:
        declared_oxum = declared_oxum_values[0]
        oxum_match = PAYLOAD_OXUM_RE.fullmatch(declared_oxum)
        if len(declared_oxum_values) > 1 or oxum_match is None:
            mismatches.append({"scope": "tag", "path": "bag-info.txt", "issue": "invalid_payload_oxum"})
        elif (int(oxum_match.group(1)), int(oxum_match.group(2))) != (payload_octets, payload_file_count):
            mismatches.append(
                {
                    "scope": "payload",
                    "path": "data",
                    "issue": "payload_oxum_mismatch",
                    "expected": declared_oxum,
                    "observed": f"{payload_octets}.{payload_file_count}",
                }
            )

    library_validation: dict[str, Any] | None = None
    if validate_with_bagit_python:
        valid, message = _bagit_validate_with_library(bag_dir)
        library_validation = {
            "requested": True,
            "valid": valid,
            "message": message,
        }
        if not valid:
            mismatches.append(
                {
                    "scope": "bagit_python",
                    "path": str(bag_dir),
                    "issue": "library_validation_failed",
                    "message": message,
                }
            )

    report_payload = {
        "schema_version": "tp.archive.bagit.validation_report.v1",
        "bag_dir": str(bag_dir),
        "valid": len(mismatches) == 0,
        "payload_rows": len(payload_rows),
        "tag_rows": len(tag_rows),
        "mismatches": mismatches,
    }
    if library_validation is not None:
        report_payload["bagit_python_validation"] = library_validation

    atomic_write_text(report_json, deterministic_json_dumps(report_payload, pretty=True) + "\n")

    if mismatches:
        print(f"Validation failed with {len(mismatches)} mismatches", file=sys.stderr)
        return EXIT_VALIDATE_ERROR

    print(f"Bag validated: {bag_dir}")
    print(f"Validation report written to {report_json}")
    return EXIT_SUCCESS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_build = subparsers.add_parser("build", help="Build deterministic BagIt package")
    parser_build.add_argument("--manifest-jsonl", required=True, help="Input archive manifest v2 JSONL")
    parser_build.add_argument("--archive-root", required=True, help="Archive root for payload sources")
    parser_build.add_argument("--bag-dir", required=True, help="Bag output directory")
    parser_build.add_argument("--report-json", default=None, help="Optional build report JSON path")
    parser_build.add_argument("--source-organization", default="UNSPECIFIED", help="Bag-Info Source-Organization")
    parser_build.add_argument(
        "--validate-with-bagit-python",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run optional bagit-python validation after build",
    )

    parser_validate = subparsers.add_parser("validate", help="Validate deterministic BagIt package")
    parser_validate.add_argument("--bag-dir", required=True, help="Bag directory")
    parser_validate.add_argument("--report-json", required=True, help="Validation report JSON path")
    parser_validate.add_argument(
        "--validate-with-bagit-python",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run optional bagit-python validation",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.command == "build":
        return _build_bag(
            manifest_path=Path(args.manifest_jsonl),
            archive_root=Path(args.archive_root),
            bag_dir=Path(args.bag_dir),
            report_json=Path(args.report_json) if args.report_json else None,
            source_organization=args.source_organization,
            validate_with_bagit_python=bool(args.validate_with_bagit_python),
        )

    return _validate_bag(
        bag_dir=Path(args.bag_dir),
        report_json=Path(args.report_json),
        validate_with_bagit_python=bool(args.validate_with_bagit_python),
    )


if __name__ == "__main__":
    raise SystemExit(main())
