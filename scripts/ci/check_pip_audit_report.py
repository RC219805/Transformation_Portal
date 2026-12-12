#!/usr/bin/env python3
"""Require readable, complete advisory evidence from pip-audit 2.10.1."""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path

MAX_REPORT_BYTES = 4 * 1024 * 1024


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


def check_report(path: Path, scanner_exit: int) -> int:
    """Return the advisory count when both the inventory and scanner exit agree."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_REPORT_BYTES:
        raise ValueError("report must be a bounded regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("report exceeds 4 MiB")

    payload = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    dependencies = payload.get("dependencies") if isinstance(payload, dict) else None
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("missing or empty dependency inventory")

    count = 0
    for dependency in dependencies:
        if not isinstance(dependency, dict) or "skip_reason" in dependency:
            raise ValueError("incomplete dependency record")
        if not all(_has_text(dependency.get(key)) for key in ("name", "version")):
            raise ValueError("malformed dependency identity")
        vulns = dependency.get("vulns")
        if not isinstance(vulns, list) or any(not isinstance(item, dict) or not _has_text(item.get("id")) for item in vulns):
            raise ValueError("malformed vulnerability inventory")
        count += len(vulns)

    if scanner_exit != (1 if count else 0):
        raise ValueError(f"scanner exit {scanner_exit} disagrees with report containing {count} advisories")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("scanner_exit", type=int)
    args = parser.parse_args()
    try:
        count = check_report(args.report, args.scanner_exit)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(1, f"Invalid advisory audit evidence for {args.report.name}: {exc}\n")
    print(f"Verified {args.report.name}: {count} advisory findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
