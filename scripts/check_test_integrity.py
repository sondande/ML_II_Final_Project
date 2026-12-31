#!/usr/bin/env python3
"""Fail on tests that cannot fail and on deferred work hidden in code. Stdlib only.

Rules:
  skip         a skip / xfail / expectedFailure marker in a test file
  no-assert    a test_* function with no assertion in it
  tautology    an assertion that holds by construction (assert True, assertEqual(x, x))
  deferral     a TO-DO / FIX-ME / X-X-X / HA-CK marker in code

An exception goes on the offending line as
  # integrity: allow <rule> until YYYY-MM-DD because <reason>
and expires on that date.

Usage: python -I scripts/check_test_integrity.py [ROOT]   (default: the repo root)
"""

from __future__ import annotations

import ast
import re
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE_DIRS = ("src", "scripts", "tests")
SKIP = re.compile(
    r"\bskip(If|Unless|Test)?\(|expectedFailure|pytest\.mark\.(skip|skipif|xfail)\b|pytest\.(skip|xfail)\("
)
# Split so this file does not flag itself.
DEFERRAL = re.compile(r"\b(" + "|".join(["TO" + "DO", "FIX" + "ME", "X" + "XX", "HA" + "CK"]) + r")\b")
ALLOW = re.compile(r"#\s*integrity:\s*allow\s+([\w-]+)\s+until\s+(\d{4}-\d{2}-\d{2})\s+because\s+\S")
ASSERT_PREFIXES = ("assert", "fail")
# pytest context managers that fail the test when the expected event does not happen.
ASSERT_CALLS = frozenset({"raises", "warns", "deprecated_call"})


def allowed(line: str, rule: str, today: date) -> bool:
    m = ALLOW.search(line)
    if m is None:
        return False
    return m.group(1) == rule and date.fromisoformat(m.group(2)) >= today


def _is_assertion(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        return name.startswith(ASSERT_PREFIXES) or name in ASSERT_CALLS
    return False


def _tautology(node: ast.AST, src: str) -> bool:
    if isinstance(node, ast.Assert):
        test = node.test
        if isinstance(test, ast.Constant):
            return bool(test.value)
        return (
            isinstance(test, ast.Compare)
            and len(test.comparators) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.Is))
            and ast.get_source_segment(src, test.left) == ast.get_source_segment(src, test.comparators[0])
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
        name, args = node.func.attr, node.args
        if name in ("assertTrue", "assertIsNotNone") and isinstance(args[0], ast.Constant) and args[0].value:
            return True
        if name in ("assertEqual", "assertIs") and len(args) >= 2:
            return ast.get_source_segment(src, args[0]) == ast.get_source_segment(src, args[1])
    return False


def check_test_file(path: Path, rel: str, today: date) -> list[str]:
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out: list[str] = []

    def report(lineno: int, rule: str, msg: str) -> None:
        if not allowed(lines[lineno - 1], rule, today):
            out.append(f"{rel}:{lineno}: {rule}: {msg}")

    for i, line in enumerate(lines, 1):
        if SKIP.search(line):
            report(i, "skip", "skipped or expected-to-fail tests hide failures")
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test")
            and not any(_is_assertion(n) for n in ast.walk(node))
        ):
            report(node.lineno, "no-assert", f"{node.name} asserts nothing")
        if isinstance(node, (ast.Assert, ast.Call)) and _tautology(node, src):
            report(node.lineno, "tautology", "assertion holds by construction")
    return out


def check(root: Path, today: date | None = None) -> list[str]:
    today = today or date.today()
    problems = []
    for d in CODE_DIRS:
        for path in sorted((root / d).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if DEFERRAL.search(line) and not allowed(line, "deferral", today):
                    problems.append(f"{rel}:{i}: deferral: finish the work or file it, don't leave a marker")
            if d == "tests" and path.name.startswith("test_"):
                problems += check_test_file(path, rel, today)
    return problems


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO
    problems = check(root)
    for p in problems:
        print(p)
    print(f"test integrity: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
