#!/usr/bin/env python3
"""Validate the shared gitleaks workflow contract."""

from __future__ import annotations

import hashlib
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / ".gitleaks.toml"
FINGERPRINTS_PATH = REPO_ROOT / ".gitleaksignore"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
FIREWALL_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci-quality-firewall.yml"

EXPECTED_RULE_ID = "generic-api-key"
EXPECTED_PATH_REGEX = r"(^|/)public/portal-assets/portal\.js$"
EXPECTED_ARTIFACT_PATH_REGEX = (
    r"(^|/)(\.venv(?:-[^/]*)?|\.runtime|\.cache|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.hypothesis|"
    r"\.pyre|\.rag_cache|\.coverage(?:\..*)?|coverage\.(?:xml|json)|htmlcov|node_modules|build|dist|"
    r"downloads|docs/api/_build|output|output_[^/]*|outputs|test_output|test_artifacts|processed_images|"
    r"processed_output|extracted_context|logs|artifacts|trial_runs|archive_reports|local_artifacts|"
    r"depth_maps_apex|artifact_store|archive/(?:experiments|deprecated|legacy)|"
    r"__pycache__|web/secure-landing/(?:node_modules|\.next|\.next-build-verify|\.next-smoke-[^/]*|"
    r"\.next-codex-[^/]*|\.metafiles|tmp|test-results|playwright-report|blob-report|\.playwright)|"
    r"cloudflare/transformationportal-worker/(?:node_modules|\.wrangler))(/|$)"
)
EXPECTED_REGEX_TARGET = "line"
EXPECTED_MATCH_REGEX = r'return normalizedReason==="auth_failure"\|\|normalizedReason==="auth"\|\|normalizedStatus===401\|\|normalizedStatus===403\?\{reason:"auth_failure"'
EXPECTED_SAM2_TILING_MATCH_REGEX = r"sam2TilingEnabled"
EXPECTED_SAM2_TILING_PATH_REGEXES = [
    r"(^|/)public/portal-assets/portal\.js$",
    r"(^|/)tests/test_app_orchestrator_runtime\.py$",
    r"(^|/)web/secure-landing/portal-src/portal\.template\.js$",
]
EXPECTED_CATALOG_PATH_REGEX = r"^docs/governance/documentation_catalog\.json$"
EXPECTED_NATIVE_RESOURCE_CONTRACT_PATH_REGEX = (
    r"^src/transformation_portal/photographic_delivery/native_resource_contract\.py$"
)
EXPECTED_CATALOG_SOURCE_HASH_REGEX = (
    r'^\n?        "(?:\.github|src|tests|scripts|web|config|schemas|requirements|policy)/'
    r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\."
    r'(?:py|pyi|js|mjs|cjs|ts|tsx|jsx|json|toml|ya?ml|sh|css|html|md|rst|txt|in)": "[0-9a-f]{64}",?$'
)
EXPECTED_CATALOG_CHUNK_SOURCE_HASH_REGEX = (
    r"^(?:7194b5cc25808899836fcbd4651b2f93c79616458b3ccca69b49febded7bcde1|"
    r"28f79941183008b1b4b0d40571bef0e86de2515a6fc9e7536bd4e500040d4dbb)$"
)
EXPECTED_SEED_FIXTURE_COMMIT = "7d48f550f184e160b670e0ad915cf38b19294531"
EXPECTED_SEED_FIXTURE_PATH_REGEX = r"^web/secure-landing/tests/seed-frontdoor-user\.test\.mjs$"
# Pin the exact quoted fixture pattern without duplicating it in code.
EXPECTED_SEED_FIXTURE_PATTERN_SHA256 = "430aefe2b580ad7869d2f6068e56ed92c8667c0d1f2031c7c22576284e870132"
EXPECTED_CI_SNIPPET = "GITLEAKS_CONFIG: .gitleaks.toml"
EXPECTED_FIREWALL_SNIPPET = "detect --config .gitleaks.toml --source . --verbose --no-git --exit-code 1"
EXPECTED_HISTORICAL_FINGERPRINTS = (
    "c31e8e3fee9f9b8159c8be85e0073acccfc0771c:tests/test_portal_backend_hardening.py:generic-api-key:295",
    "c31e8e3fee9f9b8159c8be85e0073acccfc0771c:tests/test_portal_backend_hardening.py:generic-api-key:296",
    "e9740a412e2a60471e7d9611cc79b256915b41e0:src/transformation_portal/core/storage/autotune_helpers.py:generic-api-key:79",
    "31031fc63ca1712764ede96748853289c9fc16b0:lux_depth_v2/MATERIALS_V2_V3_GUIDE.md:generic-api-key:252",
    "a3aeecbf3cc43e60a75a9d028f31922ea228a2ad:docs/PHASE2_DEPLOYMENT_GUIDE.md:curl-auth-header:176",
)


def validate_gitleaks_contract(
    config_text: str,
    ci_workflow_text: str,
    firewall_workflow_text: str,
) -> list[str]:
    """Return contract violations for the shared gitleaks setup."""
    errors: list[str] = []

    try:
        config = tomllib.loads(config_text)
    except tomllib.TOMLDecodeError as exc:
        return [f"gitleaks config is not valid TOML: {exc}"]

    errors.extend(_validate_config(config))

    if EXPECTED_CI_SNIPPET not in ci_workflow_text:
        errors.append("ci workflow must set GITLEAKS_CONFIG to .gitleaks.toml")

    if EXPECTED_FIREWALL_SNIPPET not in firewall_workflow_text:
        errors.append("ci-quality-firewall workflow must pass --config .gitleaks.toml to gitleaks detect")

    return errors


def _matches_seed_fixture_pattern(patterns: object) -> bool:
    return (
        isinstance(patterns, list)
        and len(patterns) == 1
        and isinstance(patterns[0], str)
        and hashlib.sha256(patterns[0].encode("utf-8")).hexdigest() == EXPECTED_SEED_FIXTURE_PATTERN_SHA256
    )


def validate_historical_fingerprints(ignore_bytes: bytes) -> list[str]:
    """Require the reviewed commit-bound exceptions and reject broader ignores."""
    lines = ignore_bytes.split(b"\n")
    # Gitleaks uses Go's line scanner, which stops at a 64 KiB token.
    if any(len(line) >= 64 * 1024 for line in lines):
        return [".gitleaksignore contains a line too long for the Gitleaks scanner"]

    stripped = (line.strip(b" \t\r") for line in lines)
    entries = sorted(line for line in stripped if line and not line.startswith(b"#"))
    if entries != sorted(fingerprint.encode("ascii") for fingerprint in EXPECTED_HISTORICAL_FINGERPRINTS):
        return [".gitleaksignore must contain exactly the reviewed historical false-positive fingerprints"]
    return []


def _validate_config(config: dict[str, object]) -> list[str]:
    errors: list[str] = []

    extend = config.get("extend")
    if not isinstance(extend, dict) or extend.get("useDefault") is not True:
        errors.append("gitleaks config must extend the default ruleset with useDefault = true")

    disabled_rules = extend.get("disabledRules", []) if isinstance(extend, dict) else []
    if EXPECTED_RULE_ID in disabled_rules:
        errors.append("gitleaks config must not disable the generic-api-key rule")

    legacy_global_allowlists = config.get("allowlists", [])
    if isinstance(legacy_global_allowlists, list):
        for allowlist in legacy_global_allowlists:
            if not isinstance(allowlist, dict):
                continue
            for path_regex in allowlist.get("paths", []):
                if "public/portal-assets" in str(path_regex):
                    errors.append("gitleaks config must not define a global allowlist for portal assets")
    if legacy_global_allowlists:
        errors.append("gitleaks global allowlist must use singular [allowlist] syntax for v8.21.x")

    global_allowlist = config.get("allowlist")
    if not isinstance(global_allowlist, dict):
        errors.append("gitleaks config must define exactly one ignored generated artifact directory allowlist")
    else:
        paths = global_allowlist.get("paths", [])
        path_patterns = [str(path_regex) for path_regex in paths] if isinstance(paths, list) else []
        for path_regex in path_patterns:
            if "public/portal-assets" in str(path_regex):
                errors.append("gitleaks config must not define a global allowlist for portal assets")
        if path_patterns != [EXPECTED_ARTIFACT_PATH_REGEX] or set(global_allowlist) - {"description", "paths"}:
            errors.append("gitleaks global allowlist must be scoped only to ignored generated artifact directories")

    rules = config.get("rules", [])
    if not isinstance(rules, list):
        return errors + ["gitleaks config must define exactly one generic-api-key rule extension"]
    matching_rules = [rule for rule in rules if isinstance(rule, dict) and rule.get("id") == EXPECTED_RULE_ID]
    if len(matching_rules) != 1:
        return errors + ["gitleaks config must define exactly one generic-api-key rule extension"]

    for rule in rules:
        if not isinstance(rule, dict) or rule.get("id") == EXPECTED_RULE_ID:
            continue
        other_allowlists = rule.get("allowlists", [])
        for allowlist in other_allowlists if isinstance(other_allowlists, list) else []:
            if not isinstance(allowlist, dict):
                continue
            patterns = allowlist.get("regexes")
            if isinstance(patterns, list) and EXPECTED_CATALOG_CHUNK_SOURCE_HASH_REGEX in patterns:
                errors.append("public catalog chunk digest exceptions must belong only to generic-api-key")
            if _matches_seed_fixture_pattern(patterns) or allowlist.get("paths") == [EXPECTED_SEED_FIXTURE_PATH_REGEX]:
                errors.append("historical seed-user fixture exception must belong only to generic-api-key")

    matching_rule = matching_rules[0]
    if set(matching_rule) - {"id", "allowlists"}:
        errors.append("generic-api-key rule extension must only define governed allowlists")
    allowlists = matching_rule.get("allowlists", [])
    if not isinstance(allowlists, list) or len(allowlists) != 5:
        return errors + ["generic-api-key rule extension must define exactly five narrow allowlists"]

    auth_allowlist_found = False
    sam2_allowlist_found = False
    catalog_allowlist_found = False
    catalog_chunk_allowlist_found = False
    seed_fixture_allowlist_found = False
    for allowlist in allowlists:
        if not isinstance(allowlist, dict):
            return errors + ["generic-api-key allowlists must be TOML tables"]

        if allowlist.get("condition") != "AND":
            errors.append("generic-api-key allowlists must require AND semantics")

        path_patterns = allowlist.get("paths", [])
        match_patterns = allowlist.get("regexes", [])
        expected_regex_target = EXPECTED_REGEX_TARGET
        allowed_fields = {"description", "condition", "regexTarget", "regexes", "paths"}
        if path_patterns == [EXPECTED_PATH_REGEX] and match_patterns == [EXPECTED_MATCH_REGEX]:
            auth_allowlist_found = True
        elif path_patterns == EXPECTED_SAM2_TILING_PATH_REGEXES and match_patterns == [EXPECTED_SAM2_TILING_MATCH_REGEX]:
            sam2_allowlist_found = True
        elif path_patterns == [
            EXPECTED_CATALOG_PATH_REGEX,
            EXPECTED_NATIVE_RESOURCE_CONTRACT_PATH_REGEX,
        ] and match_patterns == [EXPECTED_CATALOG_SOURCE_HASH_REGEX]:
            catalog_allowlist_found = True
        elif path_patterns == [EXPECTED_CATALOG_PATH_REGEX] and match_patterns == [EXPECTED_CATALOG_CHUNK_SOURCE_HASH_REGEX]:
            catalog_chunk_allowlist_found = True
            expected_regex_target = "secret"
        elif path_patterns == [EXPECTED_SEED_FIXTURE_PATH_REGEX] and _matches_seed_fixture_pattern(match_patterns):
            seed_fixture_allowlist_found = True
            allowed_fields.add("commits")
            if allowlist.get("commits") != [EXPECTED_SEED_FIXTURE_COMMIT]:
                errors.append("historical seed-user fixture exception must bind exactly one reviewed commit")
        else:
            errors.append("generic-api-key allowlists must be scoped only to approved false-positive patterns")
        if set(allowlist) - allowed_fields:
            errors.append("generic-api-key allowlists must use only their governed match fields")
        if allowlist.get("regexTarget") != expected_regex_target:
            if expected_regex_target == "secret":
                errors.append("documentation catalog chunk allowlist must target only its exact public source digest")
            else:
                errors.append("generic-api-key allowlists must target source lines")

    if not auth_allowlist_found:
        errors.append("generic-api-key allowlist must match only the generated auth failure false-positive branch")
    if not sam2_allowlist_found:
        errors.append("generic-api-key allowlist must match only the SAM2 tiling flag false positive")
    if not catalog_allowlist_found:
        errors.append(
            "generic-api-key allowlist must match only documentation catalog and native resource contract source SHA256 lines"
        )
    if not catalog_chunk_allowlist_found:
        errors.append("generic-api-key allowlist must match only the exact public catalog chunk source SHA256")
    if not seed_fixture_allowlist_found:
        errors.append("generic-api-key allowlist must match only the exact historical seed-user fixture lines")

    return errors


def main() -> int:
    contract_paths = (CONFIG_PATH, FINGERPRINTS_PATH, CI_WORKFLOW_PATH, FIREWALL_WORKFLOW_PATH)
    missing_paths = [path for path in contract_paths if not path.is_file()]
    if missing_paths:
        print("ERROR: gitleaks workflow contract files are missing:", file=sys.stderr)
        for path in missing_paths:
            print(f"  - {path}", file=sys.stderr)
        return 1

    errors = validate_gitleaks_contract(
        config_text=CONFIG_PATH.read_text(encoding="utf-8"),
        ci_workflow_text=CI_WORKFLOW_PATH.read_text(encoding="utf-8"),
        firewall_workflow_text=FIREWALL_WORKFLOW_PATH.read_text(encoding="utf-8"),
    )
    errors.extend(validate_historical_fingerprints(FINGERPRINTS_PATH.read_bytes()))
    if errors:
        print("ERROR: gitleaks workflow contract validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print("gitleaks workflow contract passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
