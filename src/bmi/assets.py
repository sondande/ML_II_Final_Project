"""The committed model files, each checked against its hash before it is loaded."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

MODELS = Path(__file__).resolve().parents[2] / "models"


class AssetError(RuntimeError):
    """A model file is missing or is not the one this code was checked with."""


@dataclass(frozen=True)
class Asset:
    filename: str
    sha256: str

    def verified(self, folder: Path = MODELS) -> Path:
        """Return the path, after proving the content. FairFace's file is a pickle, so this matters."""
        path = folder / self.filename
        if not path.is_file():
            raise AssetError(f"{path} is missing")
        with path.open("rb") as handle:
            found = hashlib.file_digest(handle, "sha256").hexdigest()
        if found != self.sha256:
            raise AssetError(f"{path} has changed: sha256 {found}")
        return path


REGRESSOR = Asset(
    "bmi_xgboost.json",
    "63f9bdba725d0f4f0ab091170fd3c0a82e8b48d3f7268565ff0c9a46bcc68ffb",  # pragma: allowlist secret
)
FAIRFACE = Asset(
    "res34_fairface.pt",
    "70fd412ffdbebc52e26b1f03daf71327171e1123f037561142fa8b6ce15781cb",  # pragma: allowlist secret
)
LANDMARKS = Asset(
    "shape_predictor_68_face_landmarks.dat",
    "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f",  # pragma: allowlist secret
)
# Too large to commit, so it is downloaded once to where facenet-pytorch looks for it.
EMBEDDING = Asset(
    "20180402-114759-vggface2.pt",
    "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",  # pragma: allowlist secret
)
# The same networks as ONNX files for the browser, written by web/tools/export_models.py.
BROWSER = {
    "pnet": Asset(
        "web/pnet.onnx",
        "e26c106500ff0843b0cde1c7e107a6dfc1d95653ffafa63f9287c1132ac61bd1",  # pragma: allowlist secret
    ),
    "rnet": Asset(
        "web/rnet.onnx",
        "abc0c019ab35d8f61e64bc5bd0063db92c3665c6bad706a4bbd19e6736fbc780",  # pragma: allowlist secret
    ),
    "onet": Asset(
        "web/onet.onnx",
        "54162cbb8c9524d15ea5a50cd4e3c54e85bfb31c5fbad0fef496b8ccfc8f0e89",  # pragma: allowlist secret
    ),
    "embedding": Asset(
        "web/embedding.onnx",
        "292a3bd2f6b49653503c6dde3a8b03d78f31cf2d32f0be04fe4959d6ce515811",  # pragma: allowlist secret
    ),
    "fairface": Asset(
        "web/fairface.onnx",
        "3c4eef1008154c22d94707812f2c1738ea64e222169dd4918ebb2f1462511af4",  # pragma: allowlist secret
    ),
}
EMBEDDING_URL = f"https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/{EMBEDDING.filename}"


def fetch_embedding(folder: Path | None = None) -> Path:
    """Download the face-embedding weights if they are not here, and prove their content."""
    folder = folder or Path(torch.hub.get_dir()).parent / "checkpoints"
    path = folder / EMBEDDING.filename
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(EMBEDDING_URL, str(path))
    return EMBEDDING.verified(folder)


@contextmanager
def full_unpickling() -> Iterator[None]:
    """Let facenet-pytorch read its old-format weights, which torch 2.6 refuses by default.

    Use it only around files that are already proven: verified above, or locked by uv.lock.
    """
    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    before = os.environ.get(name)
    os.environ[name] = "1"
    try:
        yield
    finally:
        if before is None:
            del os.environ[name]
        else:
            os.environ[name] = before
