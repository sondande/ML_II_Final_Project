"""Run the same photos through Python and through the browser code, and compare the answers.

    uv run python web/tools/compare.py PHOTO_OR_FOLDER... [--limit N] [--web DIR]

Exit 1 when the mean absolute difference is above 0.5 BMI points, or a face is found by one side only.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from bmi.pipeline import Predictor

ALLOWED = 0.5
REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=0, help="a seeded random sample of this many")
    parser.add_argument("--web", type=Path, default=REPO / "web", help="folder holding assets.json")
    args = parser.parse_args(argv)
    paths = [p for given in args.photos for p in (sorted(given.iterdir()) if given.is_dir() else [given])]
    if args.limit:
        paths = random.Random(0).sample(paths, min(args.limit, len(paths)))  # noqa: S311  # nosec B311
    node = shutil.which("node")
    if node is None:
        raise SystemExit("node is not installed")
    predictor = Predictor()
    python, listed = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for i, path in enumerate(paths):
            photo = Image.open(path).convert("RGB")
            python.append(predictor.predict(photo))
            raw = Path(scratch) / f"{i}.rgb"
            raw.write_bytes(np.array(photo).tobytes())
            listed.append({"file": str(raw), "width": photo.width, "height": photo.height})
        index = Path(scratch) / "list.json"
        index.write_text(json.dumps(listed), encoding="utf-8")
        done = subprocess.run(  # noqa: S603  # nosec B603
            [node, str(REPO / "web" / "test" / "run.mjs"), str(index), str(args.web)],
            capture_output=True,
            text=True,
            check=True,
        )
    browser = json.loads(done.stdout)
    pairs = [(p, b) for p, b in zip(python, browser, strict=True) if p is not None and b is not None]
    one_sided = sum((p is None) != (b is None) for p, b in zip(python, browser, strict=True))
    gaps = np.array([abs(p.bmi - b["bmi"]) for p, b in pairs])
    same = {
        name: sum(getattr(p.demographics, name) == b[name] for p, b in pairs)
        for name in ("race", "gender", "age")
    }
    landmarks = [np.abs(p.landmarks.ravel() - np.array(b["points"])).max() for p, b in pairs]
    boxes = [np.abs(np.array(p.box) - np.array(b["box"])).max() for p, b in pairs]
    print(f"photos {len(paths)}, both found a face {len(pairs)}, only one did {one_sided}")
    high = np.percentile(gaps, 95)
    print(f"BMI difference: mean {gaps.mean():.3f}, 95th percentile {high:.3f}, max {gaps.max():.3f}")
    print(f"same race, gender, age: {same}")
    print(f"largest difference in pixels: landmarks {max(landmarks)}, box {max(boxes)}")
    return 1 if one_sided or gaps.mean() > ALLOWED else 0


if __name__ == "__main__":
    raise SystemExit(main())
