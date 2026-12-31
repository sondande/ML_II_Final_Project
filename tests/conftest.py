"""Shared test setup. Every test must live in a category directory; the directory sets its marker."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
CATEGORIES = ("unit", "integration", "contract")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    uncategorized = []
    for item in items:
        parts = Path(str(item.fspath)).relative_to(REPO / "tests").parts
        if parts and parts[0] in CATEGORIES:
            item.add_marker(getattr(pytest.mark, parts[0]))
        else:
            uncategorized.append(item.nodeid)
    if uncategorized:
        raise pytest.UsageError(f"tests must live under tests/{{{','.join(CATEGORIES)}}}/: {uncategorized}")


@pytest.fixture
def repo() -> Path:
    return REPO


def run_script(
    script: Path, *args: str, home: Path | None = None, cwd: Path = REPO, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one of our scripts in a fresh interpreter, optionally with a fake home directory and stdin."""
    env = dict(os.environ)
    if home is not None:  # Path.home() reads USERPROFILE on Windows and HOME elsewhere
        env["HOME"] = env["USERPROFILE"] = str(home)
    return subprocess.run(
        [sys.executable, "-I", str(script), *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=cwd,
        check=False,
    )
