"""The post-edit hook fixes what tools can fix, reports what they can't (exit 2), and fails open.

Each test runs a copy of the hook inside a scratch repo, so nothing it fixes touches this one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from conftest import REPO, run_script

SHOW_TO_CLAUDE = 2


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", ".yamllint.yaml"):
        shutil.copy2(REPO / name, root / name)
    (root / "tests" / "unit").mkdir(parents=True)
    return root


def edit(root: Path, rel: str, content: str) -> tuple[Path, int, str]:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    payload = json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(path)}})
    result = run_script(root / "scripts" / "hooks" / "post_edit.py", cwd=root, stdin=payload)
    return path, result.returncode, result.stderr


def test_python_is_formatted_in_place_and_passes(scratch: Path) -> None:
    path, code, err = edit(scratch, "scripts/sample.py", "x=1\ny =   [1,2]\n")
    assert code == 0, err
    assert path.read_text(encoding="utf-8") == "x = 1\ny = [1, 2]\n"


def test_unfixable_python_issue_is_shown_to_claude(scratch: Path) -> None:
    _, code, err = edit(scratch, "scripts/sample.py", "def f(cmd: str) -> object:\n    return eval(cmd)\n")
    assert code == SHOW_TO_CLAUDE
    assert "S307" in err


def test_a_failing_affected_test_is_shown_to_claude(scratch: Path) -> None:
    failing = "def test_sample() -> None:\n    assert 1 == 2\n"
    _, code, err = edit(scratch, "tests/unit/test_sample.py", failing)
    assert code == SHOW_TO_CLAUDE
    assert "tests affected by this change fail" in err


def test_markdown_is_fixed_in_place(scratch: Path) -> None:
    path, code, err = edit(scratch, "docs/page.md", "# Title\n## Section\ntext\n")
    assert code == 0, err
    assert path.read_text(encoding="utf-8") == "# Title\n\n## Section\n\ntext\n"


@pytest.mark.parametrize(
    ("rel", "content", "expected"),
    [
        ("config.json", '{"a": 1,}', "json does not parse"),
        ("config.toml", "a = = 1\n", "toml does not parse"),
        ("config.yaml", "---\na: 1\na: 2\n", "duplicate"),
    ],
    ids=["json", "toml", "yaml"],
)
def test_broken_data_files_are_shown_to_claude(scratch: Path, rel: str, content: str, expected: str) -> None:
    _, code, err = edit(scratch, rel, content)
    assert code == SHOW_TO_CLAUDE
    assert expected in err


@pytest.mark.parametrize(
    "payload",
    ["not json", "{}", json.dumps({"tool_input": {"file_path": "C:/elsewhere/outside.py"}})],
    ids=["garbage", "no-file", "outside-repo"],
)
def test_hook_fails_open(scratch: Path, payload: str) -> None:
    result = run_script(scratch / "scripts" / "hooks" / "post_edit.py", cwd=scratch, stdin=payload)
    assert result.returncode == 0
    assert result.stderr == ""


def test_existing_file_outside_the_repo_is_left_alone(scratch: Path) -> None:
    outside = scratch.parent / "outside.py"
    outside.write_text("x=1\n", encoding="utf-8")
    payload = json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(outside)}})

    result = run_script(scratch / "scripts" / "hooks" / "post_edit.py", cwd=scratch, stdin=payload)

    assert result.returncode == 0
    assert outside.read_text(encoding="utf-8") == "x=1\n"
