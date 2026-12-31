"""The commit-msg hook accepts Conventional Commits and rejects each kind of violation."""

from __future__ import annotations

import pytest

from scripts import check_commit_msg as ccm


@pytest.mark.parametrize(
    "message",
    [
        "feat(app): add log lint\n\nBody text.\n",
        "fix: handle CRLF in vendor file\n",
        "refactor(agents)!: rename build target\n",
        "Merge branch 'tooling'\n",
        "docs: x\n# a comment git strips\n",
    ],
    ids=["scoped-with-body", "unscoped", "breaking", "git-merge", "comment-ignored"],
)
def test_valid_messages_pass(message: str) -> None:
    assert ccm.problems(message) == []


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("added stuff\n", "subject must be"),
        ("feature: add x\n", "subject must be"),
        ("feat:missing space\n", "subject must be"),
        ("feat(Scope): uppercase scope\n", "subject must be"),
        ("feat: " + "x" * 70 + "\n", "characters"),
        ("feat: subject\nbody without blank line\n", "blank line"),
        ("", "subject must be"),
    ],
    ids=["no-type", "unknown-type", "no-space", "bad-scope", "too-long", "no-blank-line", "empty"],
)
def test_each_violation_is_reported(message: str, expected: str) -> None:
    assert any(expected in p for p in ccm.problems(message)), ccm.problems(message)
