"""The browser app against the Python pipeline: the same inputs must give the same numbers."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
from conftest import REPO
from PIL import Image
from skimage import data
from torch.nn.functional import interpolate
from xgboost import Booster, DMatrix

from bmi import assets, features

sys.path.insert(0, str(REPO / "web" / "tools"))
import compare
import export_models

NODE = shutil.which("node") or "node"


def browser(tmp_path: Path, name: str, **job: Any) -> Any:
    (tmp_path / "job.json").write_text(json.dumps({"name": name, **job}), encoding="utf-8")
    done = subprocess.run(
        [NODE, str(REPO / "web" / "test" / "kit.mjs"), str(tmp_path / "job.json")],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def noise(tmp_path: Path, width: int, height: int) -> tuple[Image.Image, dict[str, Any]]:
    pixels = np.random.default_rng(width).integers(0, 256, (height, width, 3), dtype=np.uint8)
    (tmp_path / "image.rgb").write_bytes(pixels.tobytes())
    return Image.fromarray(pixels), {"file": str(tmp_path / "image.rgb"), "width": width, "height": height}


def as_image(result: dict[str, Any]) -> np.ndarray:
    return np.array(result["data"], np.uint8).reshape(result["height"], result["width"], 3)


@pytest.mark.parametrize(("width", "height"), [(1000, 700), (3100, 2300), (801, 1203)])
def test_thumbnail_gives_pillows_pixels(tmp_path: Path, width: int, height: int) -> None:
    image, job = noise(tmp_path, width, height)
    image.thumbnail((800, 800))
    found = as_image(browser(tmp_path, "thumbnail", side=800, **job))
    assert found.shape == (image.height, image.width, 3)
    assert np.abs(found.astype(int) - np.array(image)).max() <= 2


@pytest.mark.parametrize("to", [(160, 160), (224, 224), (400, 90)])
def test_resize_gives_pillows_pixels(tmp_path: Path, to: tuple[int, int]) -> None:
    image, job = noise(tmp_path, 301, 257)
    found = as_image(browser(tmp_path, "resize", to=list(to), kind="bilinear", **job))
    expected = np.array(image.resize(to, Image.Resampling.BILINEAR), int)
    assert np.abs(found.astype(int) - expected).max() <= 2


def test_area_resampling_gives_torchs_values(tmp_path: Path) -> None:
    image, job = noise(tmp_path, 61, 47)
    planes = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)[None]
    expected = interpolate(planes, size=(24, 12), mode="area").numpy().ravel()
    found = browser(tmp_path, "area", to=[12, 24], **job)["data"]
    assert np.allclose(found, expected, atol=1e-3)


def test_the_trees_give_xgboosts_answers(tmp_path: Path) -> None:
    rows = np.random.default_rng(0).normal(0, 0.2, (20, 535)).astype(np.float32)
    rows[:, 512:523] = np.abs(rows[:, 512:523]) * 400  # landmark distances are tens of pixels
    model = Booster()
    model.load_model(assets.REGRESSOR.verified())
    found = browser(tmp_path, "regress", model=str(assets.REGRESSOR.verified()), rows=rows.tolist())["data"]
    expected = model.predict(DMatrix(rows, feature_names=model.feature_names))
    assert np.allclose(found, expected, atol=1e-4)


def test_both_sides_name_the_same_categories_and_distances(tmp_path: Path) -> None:
    found = browser(tmp_path, "constants")
    for name in ("FAIRFACE_RACES", "FAIRFACE_GENDERS", "FAIRFACE_AGES", "TRAINED_RACES"):
        assert found[name] == list(getattr(features, name))
    assert found["TRAINED_GENDERS"] == list(features.TRAINED_GENDERS)
    assert found["TRAINED_AGES"] == list(features.TRAINED_AGES)
    points = np.random.default_rng(1).integers(0, 300, (68, 2))
    expected = features.landmark_features(points)
    ours = [float(np.linalg.norm(points[a] - points[b])) for a, b in found["DISTANCES"]]
    ours += [ours[a] / ours[b] for a, b in found["RATIOS"]]
    assert np.allclose(ours, expected)


def test_the_page_gives_the_same_estimate_as_python(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photo = data.astronaut()  # type: ignore[no-untyped-call]
    for side in (512, 1200, 3000):
        Image.fromarray(photo).resize((side, side)).save(tmp_path / f"{side}.png")
    assert compare.main([str(tmp_path)]) == 0
    assert "both found a face 3, only one did 0" in capsys.readouterr().out


def test_export_writes_networks_and_their_list(tmp_path: Path) -> None:
    folder = tmp_path / "web"
    assert export_models.main([str(folder), str(tmp_path / "assets.json")]) == 0
    listed = json.loads((tmp_path / "assets.json").read_text(encoding="utf-8"))
    assert set(listed) == {*assets.BROWSER, "landmarks", "regressor"}
    for name in assets.BROWSER:
        onnx.checker.check_model(onnx.load(folder / f"{name}.onnx"))
