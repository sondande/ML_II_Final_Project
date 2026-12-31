"""Unit tests for the edit hook's pure logic and the affected-tests wrapper (no real tools run)."""

from __future__ import annotations

import io
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.hooks import affected_tests as at
from scripts.hooks import post_edit as pe


def payload(path: Path) -> str:
    return json.dumps({"tool_input": {"file_path": str(path)}})


def test_edited_file_accepts_a_file_inside_the_repo() -> None:
    target = pe.REPO / "pyproject.toml"
    assert pe.edited_file(payload(target)) == target


@pytest.mark.parametrize("raw", ["not json", "{}", '{"tool_input": null}', '{"tool_input": {}}'])
def test_edited_file_ignores_malformed_payloads(raw: str) -> None:
    assert pe.edited_file(raw) is None


def test_edited_file_ignores_missing_and_outside_files(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    assert pe.edited_file(payload(outside)) is None
    assert pe.edited_file(payload(pe.REPO / "does-not-exist.py")) is None


@pytest.mark.parametrize(
    ("loader", "text", "expected"),
    [
        ("json", '{"a": 1}', 0),
        ("json", "{,}", 1),
        ("toml", "a = 1\n", 0),
        ("toml", "a = =\n", 1),
    ],
)
def test_check_data_reports_only_unparseable_files(
    tmp_path: Path, loader: str, text: str, expected: int
) -> None:
    f = tmp_path / "f"
    f.write_text(text, encoding="utf-8")
    problems = pe.check_data(str(f), loader)
    assert len(problems) == expected
    assert all("does not parse" in p for p in problems)


def test_every_dispatched_suffix_has_a_check() -> None:
    assert set(pe.CHECKS) == {".py", ".md", ".yaml", ".yml", ".json", ".toml"}


def run_main(monkeypatch: pytest.MonkeyPatch, stdin: str, problems: list[str]) -> tuple[int, str]:
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    monkeypatch.setitem(pe.CHECKS, ".toml", lambda _p: problems)
    return pe.main(), ""


def test_main_exits_2_with_a_report_when_problems_remain(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run_main(monkeypatch, payload(pe.REPO / "pyproject.toml"), ["something is wrong"])
    assert code == pe.SHOW_TO_CLAUDE
    err = capsys.readouterr().err
    assert "pyproject.toml: fix these" in err
    assert "something is wrong" in err


def test_main_is_silent_when_clean_or_unsupported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_main(monkeypatch, payload(pe.REPO / "pyproject.toml"), [])[0] == 0
    assert run_main(monkeypatch, payload(pe.REPO / "Makefile"), ["ignored"])[0] == 0
    assert capsys.readouterr().err == ""


def test_main_fails_open_when_a_tool_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(_p: str) -> list[str]:
        raise FileNotFoundError("ruff")

    monkeypatch.setattr("sys.stdin", io.StringIO(payload(pe.REPO / "pyproject.toml")))
    monkeypatch.setitem(pe.CHECKS, ".toml", boom)
    assert pe.main() == 0
    assert "skipped" in capsys.readouterr().err


def test_long_reports_are_truncated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_main(monkeypatch, payload(pe.REPO / "pyproject.toml"), ["x" * 10_000])
    assert len(capsys.readouterr().err) <= pe.MAX_REPORT + 1


@pytest.mark.parametrize(("pytest_exit", "ours"), [(0, 0), (1, 1), (2, 2), (5, 0)])
def test_affected_tests_treats_no_tests_as_success(
    monkeypatch: pytest.MonkeyPatch, pytest_exit: int, ours: int
) -> None:
    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        assert "--testmon" in cmd
        return subprocess.CompletedProcess(cmd, pytest_exit)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert at.main() == ours


class FakeRun:
    """Records the tool calls the hook makes and answers each by tool name."""

    def __init__(self, answers: dict[str, tuple[int, str]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *cmd: str) -> tuple[int, str]:
        self.calls.append(cmd)
        return self.answers.get(" ".join(cmd[:2]), (0, ""))


def test_python_edit_formats_then_fixes_then_lints_then_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRun({})
    monkeypatch.setattr(pe, "run", fake)
    assert pe.check_python("scripts/x.py") == []
    assert [c[:2] for c in fake.calls[:3]] == [("ruff", "format"), ("ruff", "check"), ("ruff", "check")]
    assert fake.calls[1][2] == "--fix"
    assert "affected_tests.py" in fake.calls[3][1]


def test_python_edit_reports_lint_and_test_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pe,
        "run",
        FakeRun({"python scripts/hooks/affected_tests.py": (1, "FAILED t"), "ruff check": (1, "E501")}),
    )
    problems = pe.check_python("scripts/x.py")
    assert any("E501" in p for p in problems)
    assert any("FAILED t" in p for p in problems)


@pytest.mark.parametrize(("check", "tool"), [(pe.check_markdown, "rumdl"), (pe.check_yaml, "yamllint")])
def test_text_checks_report_tool_output_only_on_failure(
    monkeypatch: pytest.MonkeyPatch, check: Callable[[str], list[str]], tool: str
) -> None:
    monkeypatch.setattr(pe, "run", FakeRun({}))
    assert check("f") == []
    monkeypatch.setattr(pe, "run", FakeRun({f"{tool} check": (1, "bad"), f"{tool} -s": (1, "bad")}))
    assert any("bad" in p for p in check("f"))


def test_run_executes_a_real_tool_and_returns_its_exit_code_and_output() -> None:
    code, out = pe.run("python", "-c", "import sys; print('hi'); sys.exit(3)")
    assert (code, out) == (3, "hi")
