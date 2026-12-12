#!/usr/bin/env python3
"""Check that unittest.mock decorators cannot import absent ML dependencies."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ML_MODULES = {"torch", "transformers"}
PATCH_NAMES = {"patch", "mock.patch", "unittest.mock.patch"}


def qualified_name(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{qualified_name(node.value)}.{node.attr}"
    return ""


def first_argument(call: ast.Call, keyword: str) -> ast.expr | None:
    if call.args:
        return call.args[0]
    return next((arg.value for arg in call.keywords if arg.arg == keyword), None)


def dependency(node: ast.expr | None) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.partition(".")[0]
    return ""


def assignments(body: list[ast.stmt]) -> Iterator[tuple[str, ast.expr]]:
    for item in body:
        if isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    yield target.id, item.value


def imported_dependencies(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for item in body:
        if isinstance(item, ast.Import):
            names.update(alias.name.partition(".")[0] for alias in item.names)
        elif isinstance(item, ast.ImportFrom) and item.level == 0 and item.module:
            names.add(item.module.partition(".")[0])
    return names & ML_MODULES


def catches_missing_import(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Tuple):
        return any(catches_missing_import(item) for item in node.elts)
    return qualified_name(node) in {"ImportError", "ModuleNotFoundError"}


def availability_flags(body: list[ast.stmt]) -> dict[str, set[str]]:
    """Resolve flags set true by an import and false by its import-error handler."""
    flags = {}
    for item in body:
        if not isinstance(item, ast.Try):
            continue
        modules = imported_dependencies(item.body)
        if not modules:
            continue
        available = {name for name, value in assignments(item.body + item.orelse) if constant(value, True)}
        for handler in item.handlers:
            if catches_missing_import(handler.type):
                for name, value in assignments(handler.body):
                    if name in available and constant(value, False):
                        flags[name] = modules
    return flags


def constant(node: ast.AST | None, value: bool) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def guarded_modules(condition: ast.expr | None, flags: dict[str, set[str]]) -> set[str]:
    if constant(condition, True):
        return ML_MODULES
    if isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not) and isinstance(condition.operand, ast.Name):
        return flags.get(condition.operand.id, set())
    if isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.Or):
        return set().union(*(guarded_modules(item, flags) for item in condition.values))
    return set()


def marker_guard(mark: ast.expr, flags: dict[str, set[str]]) -> set[str]:
    if isinstance(mark, (ast.List, ast.Tuple)):
        return set().union(*(marker_guard(item, flags) for item in mark.elts))
    target = mark.func if isinstance(mark, ast.Call) else mark
    name = qualified_name(target)
    if name == "pytest.mark.skip":
        return ML_MODULES
    if name == "pytest.mark.skipif" and isinstance(mark, ast.Call):
        return guarded_modules(first_argument(mark, "condition"), flags)
    return set()


def collection_guards(body: list[ast.stmt], flags: dict[str, set[str]]) -> set[str]:
    modules = set()
    for name, value in assignments(body):
        if name == "pytestmark":
            modules.update(marker_guard(value, flags))
        if isinstance(value, ast.Call) and qualified_name(value.func) == "pytest.importorskip":
            modules.add(dependency(first_argument(value, "modname")))
    for item in body:
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Call):
            if qualified_name(item.value.func) == "pytest.importorskip":
                modules.add(dependency(first_argument(item.value, "modname")))
    return modules & ML_MODULES


def violations(node: ast.AST, guarded: set[str], flags: dict[str, set[str]]) -> Iterator[tuple[int, str]]:
    definitions = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    if isinstance(node, definitions):
        guarded = guarded.union(*(marker_guard(mark, flags) for mark in node.decorator_list))
    if isinstance(node, (ast.Module, ast.ClassDef)):
        flags = flags | availability_flags(node.body)
        guarded = guarded | collection_guards(node.body, flags)
    if isinstance(node, definitions):
        for mark in node.decorator_list:
            if isinstance(mark, ast.Call) and qualified_name(mark.func) in PATCH_NAMES:
                module = dependency(first_argument(mark, "target"))
                if module in ML_MODULES and module not in guarded:
                    yield mark.lineno, module
    # A guard inside the test body runs after the patch wrapper imports its target.
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for child in ast.iter_child_nodes(node):
            yield from violations(child, guarded, flags)


def main(paths_file: Path, tracked: bool) -> int:
    files = [os.fsdecode(path) for path in paths_file.read_bytes().split(b"\0") if path]
    violation_files = 0
    for path in files:
        try:
            if tracked:
                source = Path(path).read_bytes()
            else:
                source = subprocess.check_output(["git", "show", f":{path}"])
            if not any(module.encode() in source for module in ML_MODULES):
                continue
            matches = list(violations(ast.parse(source, filename=path), set(), {}))
        except (OSError, subprocess.CalledProcessError, SyntaxError, ValueError) as exc:
            print(f"ERROR: Could not inspect test file {path}: {exc}", file=sys.stderr)
            return 1
        if matches:
            violation_files += 1
            print(f"✗ ML mock without import guard: {path}")
            for line, module in matches:
                print(f"  Line {line}: {module}")

    if violation_files:
        print(f"ERROR: {violation_files} ML test isolation violation(s) detected")
        print("Guard the module, enclosing class, or individual test before its patch wrapper imports the dependency.")
        print("Use pytest.importorskip at collection or an import-backed pytest.mark.skipif.")
        print("See docs/architecture/ADR-031-test-dependency-isolation.md.")
        return 1
    print(f"✓ ML test isolation verified ({len(files)} Python files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2] == "--tracked"))
