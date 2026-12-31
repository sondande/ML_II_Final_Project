"""A model file is loaded only when its content is the content that was checked."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import torch

from bmi import assets


def asset(content: bytes) -> assets.Asset:
    return assets.Asset("m.bin", hashlib.sha256(content).hexdigest())


def test_an_unchanged_file_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "m.bin").write_bytes(b"weights")
    assert asset(b"weights").verified(tmp_path) == tmp_path / "m.bin"


def test_a_changed_or_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(assets.AssetError, match="missing"):
        asset(b"weights").verified(tmp_path)
    (tmp_path / "m.bin").write_bytes(b"tampered")
    with pytest.raises(assets.AssetError, match="has changed"):
        asset(b"weights").verified(tmp_path)


def test_a_download_is_verified_before_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []

    def fake(url: str, dst: str) -> None:
        fetched.append(url)
        Path(dst).write_bytes(b"not the real weights")

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake)
    with pytest.raises(assets.AssetError, match="has changed"):
        assets.fetch_embedding(tmp_path / "cache")
    assert fetched == [assets.EMBEDDING_URL]


@pytest.mark.parametrize("before", [None, "0"])
def test_full_unpickling_is_undone(monkeypatch: pytest.MonkeyPatch, before: str | None) -> None:
    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    if before is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, before)
    with assets.full_unpickling():
        assert os.environ[name] == "1"
    assert os.environ.get(name) == before
