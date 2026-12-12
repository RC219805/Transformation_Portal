#!/usr/bin/env bash
# Scan staged tests locally, or all tracked tests in the ADR-031 firewall.
set -euo pipefail

echo "🔍 Checking ML test isolation (ADR-031)..."

TEST_FILES=$(mktemp)
trap 'rm -f "$TEST_FILES"' EXIT

case "$#:${1-}" in
    0:)
        git diff --cached --name-only --diff-filter=ACM -z -- 'tests/*.py' > "$TEST_FILES"
        if [ ! -s "$TEST_FILES" ]; then
            echo '✓ No test files modified'
            exit 0
        fi
        ;;
    1:--tracked)
        git ls-files -z -- 'tests/*.py' > "$TEST_FILES"
        if [ ! -s "$TEST_FILES" ]; then
            echo 'ERROR: No tracked Python test files to scan' >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 [--tracked]" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$("$SCRIPT_DIR/../setup/resolve_python_311.sh")"
"$PYTHON_BIN" -I "$SCRIPT_DIR/check_ml_test_isolation.py" "$TEST_FILES" "${1-}"
