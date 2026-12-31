#!/usr/bin/env python3
"""commit-msg hook: enforce Conventional Commits on the subject line.

Usage: python scripts/check_commit_msg.py COMMIT_MSG_FILE
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = ("feat", "fix", "docs", "refactor", "test", "build", "ci", "chore", "perf", "style", "revert")
SUBJECT = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9][a-z0-9./-]*\))?!?: \S.*$")
MAX_SUBJECT = 72
# Git writes these itself; they are not ours to reformat.
GIT_GENERATED = ("Merge ", 'Revert "', "fixup! ", "squash! ", "amend! ")


def problems(message: str) -> list[str]:
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    subject = lines[0] if lines else ""
    if subject.startswith(GIT_GENERATED):
        return []
    found = []
    if not SUBJECT.match(subject):
        found.append(f"subject must be '<type>(<scope>): <summary>' with type in {', '.join(TYPES)}")
    if len(subject) > MAX_SUBJECT:
        found.append(f"subject is {len(subject)} characters; keep it to {MAX_SUBJECT}")
    if len(lines) > 1 and lines[1].strip():
        found.append("leave a blank line between the subject and the body")
    return found


def main() -> int:
    found = problems(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for p in found:
        print(f"commit-msg: {p}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
