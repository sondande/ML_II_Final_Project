"""`python -m bmi photo.jpg`: estimate without a browser. Exit 1 when no face is found."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from bmi.pipeline import Predictor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bmi", description=__doc__)
    parser.add_argument("photo", type=Path)
    args = parser.parse_args(argv)
    with Image.open(args.photo) as photo:
        found = Predictor().predict(ImageOps.exif_transpose(photo))
    if found is None:
        print(json.dumps({"error": "no face found"}))
        return 1
    print(json.dumps({"bmi": round(found.bmi, 2), "box": found.box}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
