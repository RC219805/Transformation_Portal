#!/usr/bin/env python3
"""Audit the complete hashed editorial lock without installing its native wheels."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from packaging.version import Version

from scripts.ci.check_pip_audit_report import check_report
from scripts.setup.editorial_runtime import LOCK_PATH, load_contract

REPORT = Path("editorial-audit-report.json")


def main() -> int:
    """Require a fresh, exact inventory and block every reported advisory."""
    try:
        contract, _, pins = load_contract()
        expected = {name: Version(version) for name, (version, _) in pins.items()}
        command = [
            "pip-audit",
            "--strict",
            "--disable-pip",
            "--require-hashes",
            "--requirement",
            str(LOCK_PATH),
            "--format",
            "json",
        ]
        with REPORT.open("xb") as output:
            scan = subprocess.run(command, stdout=output, check=False)
        findings = check_report(REPORT, scan.returncode, expected)
    except (OSError, KeyError, ValueError, RecursionError) as exc:
        print(f"Invalid editorial audit evidence for {LOCK_PATH.name}: {exc}", file=sys.stderr)
        return 1
    print(f"Verified {len(expected)} editorial pins, advisories={findings}, lock sha256={contract['lock_sha256']}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
