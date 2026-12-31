"""Each integrity rule must fire on a planted violation and stay quiet on clean code."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from scripts import check_test_integrity as cti

TODAY = date(2026, 12, 19)
CLEAN = "def test_x():\n    assert 1 + 1 == 2\n"
# Markers are assembled at runtime so this file does not trip the checker it tests.
TD, XF, SK = "TO" + "DO", "x" + "fail", "sk" + "ip"


def problems_for(tmp_path: Path, files: dict[str, str]) -> list[str]:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return cti.check(tmp_path, TODAY)


def planted(body: str) -> dict[str, str]:
    return {"tests/unit/test_planted.py": "import pytest\n\n" + body}


def test_clean_code_passes(tmp_path: Path) -> None:
    assert problems_for(tmp_path, {"tests/unit/test_ok.py": CLEAN, "scripts/tool.py": "x = 1\n"}) == []


@pytest.mark.parametrize(
    ("body", "rule"),
    [
        (f"@pytest.mark.{SK}(reason='later')\ndef test_a():\n    assert 1\n", "skip"),
        (f"@pytest.mark.{XF}\ndef test_a():\n    assert 1 == 2\n", "skip"),
        ("def test_a():\n    compute = 1 + 1\n", "no-assert"),
        ("def test_a():\n    assert True\n", "tautology"),
        ("def test_a():\n    v = 3\n    assert v == v\n", "tautology"),
    ],
    ids=["skip-marker", "xfail-marker", "no-assertion", "assert-true", "self-comparison"],
)
def test_planted_test_smell_is_flagged(tmp_path: Path, body: str, rule: str) -> None:
    found = problems_for(tmp_path, planted(body))
    assert any(f": {rule}:" in p for p in found), found


def test_pytest_raises_counts_as_an_assertion(tmp_path: Path) -> None:
    body = "def test_a():\n    with pytest.raises(ValueError):\n        int('x')\n"
    assert problems_for(tmp_path, planted(body)) == []


def test_deferral_marker_in_code_is_flagged(tmp_path: Path) -> None:
    found = problems_for(tmp_path, {"scripts/tool.py": f"x = 1  # {TD}: handle errors\n"})
    assert any(": deferral:" in p for p in found), found


def test_unexpired_exception_with_reason_is_accepted(tmp_path: Path) -> None:
    line = f"x = 1  # {TD} # integrity: allow deferral until 2027-01-31 because upstream fix pending\n"
    assert problems_for(tmp_path, {"scripts/tool.py": line}) == []


def test_expired_exception_is_flagged(tmp_path: Path) -> None:
    line = f"x = 1  # {TD} # integrity: allow deferral until 2026-12-18 because upstream fix pending\n"
    assert any(": deferral:" in p for p in problems_for(tmp_path, {"scripts/tool.py": line}))
