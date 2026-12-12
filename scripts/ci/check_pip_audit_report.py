#!/usr/bin/env python3
"""Require readable, complete advisory evidence from pip-audit 2.10.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
from pathlib import Path

from packaging.markers import UndefinedEnvironmentName
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

MAX_FILE_BYTES = 4 * 1024 * 1024


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _read_bounded(path: Path) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} must be a bounded regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} exceeds 4 MiB")
    return raw


def _add_pin(inventory: dict[str, Version], name: str, version: str) -> None:
    key = canonicalize_name(name, validate=True)
    try:
        parsed = Version(version)
    except InvalidVersion as exc:
        raise ValueError(f"invalid version for {key}: {version!r}") from exc
    if key in inventory:
        raise ValueError(f"duplicate package {key}: first {inventory[key]}, repeated {parsed}")
    inventory[key] = parsed


def _active_pins(raw: bytes) -> dict[str, Version]:
    """Read standalone pip-compile pins in the scanner's marker environment."""
    pins: dict[str, Version] = {}
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(re.split(r"\s+#", line, maxsplit=1)[0])
        specs = list(requirement.specifier)
        if len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version:
            raise ValueError(f"expected one exact pin on lock line {number} for {requirement.name}")
        if requirement.marker is None or requirement.marker.evaluate():
            _add_pin(pins, requirement.name, specs[0].version)
    if not pins:
        raise ValueError("empty applicable lock inventory")
    return pins


def _compare_pins(expected: dict[str, Version], reported: dict[str, Version]) -> None:
    differences = []
    for name in sorted(expected.keys() | reported.keys()):
        if name not in reported:
            differences.append(f"missing {name}=={expected[name]}")
        elif name not in expected:
            differences.append(f"unexpected {name}=={reported[name]}")
        elif expected[name] != reported[name]:
            differences.append(f"expected {name}=={expected[name]}, observed {name}=={reported[name]}")
    if differences:
        raise ValueError("inventory mismatch: " + ", ".join(differences))


def check_report(path: Path, scanner_exit: int, expected: dict[str, Version]) -> int:
    """Return the advisory count only for an exact inventory and consistent scanner exit."""
    raw = _read_bounded(path)

    payload = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    dependencies = payload.get("dependencies") if isinstance(payload, dict) else None
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("missing or empty dependency inventory")

    reported: dict[str, Version] = {}
    count = 0
    for dependency in dependencies:
        if not isinstance(dependency, dict):
            raise ValueError("incomplete dependency record")
        if "skip_reason" in dependency:
            name = dependency.get("name", "<unknown>")
            pin = expected.get(canonicalize_name(name)) if isinstance(name, str) else None
            raise ValueError(f"skipped package {name}" + (f", expected {name}=={pin}" if pin is not None else ""))
        if not all(_has_text(dependency.get(key)) for key in ("name", "version")):
            raise ValueError("malformed dependency identity")
        _add_pin(reported, dependency["name"], dependency["version"])
        vulns = dependency.get("vulns")
        if not isinstance(vulns, list) or any(not isinstance(item, dict) or not _has_text(item.get("id")) for item in vulns):
            raise ValueError(f"malformed vulnerability inventory for {dependency['name']}")
        count += len(vulns)

    _compare_pins(expected, reported)
    if scanner_exit != (1 if count else 0):
        raise ValueError(f"scanner exit {scanner_exit} disagrees with report containing {count} advisories")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("scanner_exit", type=int)
    parser.add_argument("--lockfile", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.lockfile.suffix != ".txt" or args.report.name != args.lockfile.with_suffix(".json").name:
            raise ValueError("report filename does not match lockfile")
        lock = _read_bounded(args.lockfile)
        expected = _active_pins(lock)
        count = check_report(args.report, args.scanner_exit, expected)
    except (OSError, ValueError, UndefinedEnvironmentName, RecursionError) as exc:
        parser.exit(1, f"Invalid advisory audit evidence for {args.lockfile.name} and {args.report.name}: {exc}\n")
    print(
        f"Verified {args.report.name}: {count} advisory findings, {len(expected)} applicable pins, "
        f"{args.lockfile.name} sha256={hashlib.sha256(lock).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
