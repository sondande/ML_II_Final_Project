"""Facts about this repository's own files."""

from __future__ import annotations

import json

import pytest
from conftest import REPO

from bmi import assets


@pytest.mark.parametrize("asset", [assets.REGRESSOR, assets.FAIRFACE, assets.LANDMARKS])
def test_every_committed_model_is_the_one_the_code_was_checked_with(asset: assets.Asset) -> None:
    assert asset.verified().stat().st_size > 500_000


@pytest.mark.parametrize("name", assets.BROWSER)
def test_the_browser_gets_the_networks_the_code_was_checked_with(name: str) -> None:
    assert assets.BROWSER[name].verified().stat().st_size > 10_000


def test_the_page_checks_for_the_same_hashes_as_python() -> None:
    listed = json.loads((REPO / "web" / "assets.json").read_text(encoding="utf-8"))
    known = {**assets.BROWSER, "landmarks": assets.LANDMARKS, "regressor": assets.REGRESSOR}
    assert {name: entry["sha256"] for name, entry in listed.items()} == {
        name: asset.sha256 for name, asset in known.items()
    }
    for name, asset in known.items():
        assert (REPO / "web" / listed[name]["path"]).resolve() == asset.verified().resolve()


def test_claude_reads_the_same_instructions_as_other_agents() -> None:
    assert (REPO / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"
    assert "make verify" in (REPO / "AGENTS.md").read_text(encoding="utf-8")
