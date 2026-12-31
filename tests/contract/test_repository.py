"""Facts about this repository's own files."""

from __future__ import annotations

import pytest
from conftest import REPO

from bmi import assets


@pytest.mark.parametrize("asset", [assets.REGRESSOR, assets.FAIRFACE, assets.LANDMARKS])
def test_every_committed_model_is_the_one_the_code_was_checked_with(asset: assets.Asset) -> None:
    assert asset.verified().stat().st_size > 500_000


def test_claude_reads_the_same_instructions_as_other_agents() -> None:
    assert (REPO / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"
    assert "make verify" in (REPO / "AGENTS.md").read_text(encoding="utf-8")
