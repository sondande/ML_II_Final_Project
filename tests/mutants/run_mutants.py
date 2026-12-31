"""Plant known bugs in a scratch copy and require the unit tests to fail on each one.

Usage (repo root): uv run python tests/mutants/run_mutants.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FEATURES = "src/bmi/features.py"
ASSETS = "src/bmi/assets.py"
LIVE = "src/bmi/live.py"
INTEGRITY = "scripts/check_test_integrity.py"
MESSAGE = "scripts/check_commit_msg.py"
SUITE = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:randomly", "-p", "no:cacheprovider",
         "--no-testmon", "tests/unit"]  # fmt: skip

# (what the bug does, file, exact text to replace, replacement). Each text must occur exactly once.
MUTANTS: list[tuple[str, str, str, str]] = [
    (
        "genders swap columns, the bug the old app had",
        FEATURES,
        'TRAINED_GENDERS = ("Female", "Male")',
        'TRAINED_GENDERS = ("Male", "Female")',
    ),
    (
        "two races swap columns, the bug the old app had",
        FEATURES,
        '("Black", "East Asian", "Latino_Hispanic", "White")',
        '("Black", "Latino_Hispanic", "East Asian", "White")',
    ),
    ("ages read from the gender outputs", FEATURES, "logits[races + genders :]", "logits[races:]"),
    ("a distance uses the wrong landmark", FEATURES, '"jaw_width": (0, 16)', '"jaw_width": (0, 15)'),
    ("a changed model file is loaded", ASSETS, "if found != self.sha256:", "if False:"),
    ("every frame is estimated", LIVE, "if now >= self._due:", "if True:"),
    ("tests without assertions pass", INTEGRITY,
     "            and not any(_is_assertion(n) for n in ast.walk(node))", "            and False"),
    ("any commit subject passes", MESSAGE, "    if not SUBJECT.match(subject):", "    if False:"),
]  # fmt: skip


def survives(number: int, file: str, old: str, new: str) -> bool:
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "repo"
        for folder in ("src", "scripts", "tests"):
            shutil.copytree(REPO / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(REPO / "pyproject.toml", copy)
        target = copy / file
        text = target.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise SystemExit(f"mutant {number}: its text must occur exactly once in {file}")
        target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
        # The copy's source must be imported, not the installed one.
        env = {**os.environ, "PYTHONPATH": str(copy / "src")}
        done = subprocess.run(SUITE, cwd=copy, env=env, capture_output=True, check=False)
        return done.returncode == 0


def main() -> int:
    survivors = 0
    for number, (what, file, old, new) in enumerate(MUTANTS, 1):
        alive = survives(number, file, old, new)
        survivors += alive
        print(f"{'SURVIVED' if alive else 'killed  '}  M{number}  {what}")
    print(f"surviving mutants: {survivors}")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
