#!/usr/bin/env python3
"""Run only the tests affected by recent changes (pytest-testmon).

pytest exits 5 when it selects no tests; for an affected-only run that means "nothing to re-test",
which is success. Every other exit code passes through unchanged.
"""

from __future__ import annotations

import subprocess
import sys

NO_TESTS_COLLECTED = 5


def main() -> int:
    cmd = [sys.executable, "-m", "pytest", "-q", "--testmon", "-p", "no:randomly", *sys.argv[1:]]
    code = subprocess.run(cmd, check=False).returncode
    return 0 if code == NO_TESTS_COLLECTED else code


if __name__ == "__main__":
    raise SystemExit(main())
