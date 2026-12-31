"""Each checker's CLI exits 0 on a clean input and 1 on a planted violation, and says why."""

from __future__ import annotations

from pathlib import Path

from conftest import REPO, run_script

SCRIPTS = REPO / "scripts"


def test_integrity_cli_passes_on_this_repo() -> None:
    result = run_script(SCRIPTS / "check_test_integrity.py")
    assert result.returncode == 0, result.stdout


def test_integrity_cli_fails_on_a_planted_empty_test(tmp_path: Path) -> None:
    planted = tmp_path / "tests" / "unit" / "test_empty.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("def test_nothing():\n    value = 1\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()

    result = run_script(SCRIPTS / "check_test_integrity.py", str(tmp_path))

    assert result.returncode == 1
    assert "no-assert" in result.stdout


def test_commit_msg_cli_accepts_and_rejects(tmp_path: Path) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.write_text("feat(app): add a check\n", encoding="utf-8")
    bad.write_text("updated things\n", encoding="utf-8")

    assert run_script(SCRIPTS / "check_commit_msg.py", str(good)).returncode == 0
    rejected = run_script(SCRIPTS / "check_commit_msg.py", str(bad))
    assert rejected.returncode == 1
    assert "subject must be" in rejected.stderr
