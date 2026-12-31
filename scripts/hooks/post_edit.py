#!/usr/bin/env python3
"""Claude Code PostToolUse hook: standardize a file right after an agent edits it.

Fixes what the tools can fix (ruff format, ruff --fix, rumdl --fix), then reports what is left. For
Python it also re-runs the tests the change affects (pytest-testmon). Problems go to stderr with exit
code 2, which Claude Code shows to Claude so it can repair them in the same turn; the edit itself has
already happened and is never undone. The hook fails open: bad input, a file outside the repo or a
missing tool means exit 0, so it can never wedge a session.
"""

from __future__ import annotations

import json
import subprocess  # nosec B404 - runs pinned tools with a fixed argv, never a shell
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BIN = Path(sys.executable).parent
MAX_REPORT = 4000
SHOW_TO_CLAUDE = 2


def run(*cmd: str) -> tuple[int, str]:
    tool = BIN / cmd[0]
    argv = [str(tool) if tool.exists() or tool.with_suffix(".exe").exists() else cmd[0], *cmd[1:]]
    result = subprocess.run(  # nosec B603 - argv is built from literals in this file
        argv, cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return result.returncode, (result.stdout + result.stderr).strip()


def check_python(path: str) -> list[str]:
    run("ruff", "format", "--quiet", path)
    run("ruff", "check", "--fix", "--quiet", path)
    problems = []
    code, out = run("ruff", "check", "--quiet", path)
    if code:
        problems.append(f"ruff (not auto-fixable):\n{out}")
    code, out = run("python", "scripts/hooks/affected_tests.py", "--no-header", "-p", "no:cacheprovider")
    if code:
        problems.append(f"tests affected by this change fail:\n{out}")
    return problems


def check_markdown(path: str) -> list[str]:
    run("rumdl", "check", "--fix", "--quiet", path)
    code, out = run("rumdl", "check", "--quiet", path)
    return [f"rumdl:\n{out}"] if code else []


def check_yaml(path: str) -> list[str]:
    code, out = run("yamllint", "-s", path)
    return [f"yamllint:\n{out}"] if code else []


def check_data(path: str, loader: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        json.loads(text) if loader == "json" else tomllib.loads(text)
    except ValueError as e:  # json.JSONDecodeError and tomllib.TOMLDecodeError are ValueErrors
        return [f"{loader} does not parse: {e}"]
    return []


def check_json(path: str) -> list[str]:
    return check_data(path, "json")


def check_toml(path: str) -> list[str]:
    return check_data(path, "toml")


CHECKS: dict[str, Callable[[str], list[str]]] = {
    ".py": check_python,
    ".md": check_markdown,
    ".yaml": check_yaml,
    ".yml": check_yaml,
    ".json": check_json,
    ".toml": check_toml,
}


def edited_file(payload: str) -> Path | None:
    try:
        raw = json.loads(payload)["tool_input"]["file_path"]
    except (ValueError, KeyError, TypeError):
        return None
    path = Path(raw).resolve()
    if not path.is_file() or not path.is_relative_to(REPO):
        return None
    return path


def main() -> int:
    path = edited_file(sys.stdin.read())
    check = CHECKS.get(path.suffix) if path else None
    if path is None or check is None:
        return 0
    try:
        problems = check(str(path.relative_to(REPO)))
    except OSError as e:  # a missing tool must not wedge the session
        print(f"post-edit hook skipped: {e}", file=sys.stderr)
        return 0
    if not problems:
        return 0
    report = f"{path.relative_to(REPO)}: fix these before moving on.\n\n" + "\n\n".join(problems)
    print(report[:MAX_REPORT], file=sys.stderr)
    return SHOW_TO_CLAUDE


if __name__ == "__main__":
    raise SystemExit(main())
