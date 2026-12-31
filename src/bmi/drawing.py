"""Draws what was found. Kept apart from the models so it can be tested without them."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

BOX = (0, 255, 0)
POINT = (255, 255, 0)
TEXT = (0, 0, 255)


def box(photo: Image.Image, where: tuple[int, int, int, int], label: str) -> Image.Image:
    """Return a copy of the photo with the face outlined and labelled."""
    marked = photo.convert("RGB")
    draw = ImageDraw.Draw(marked)
    draw.rectangle(where, outline=BOX, width=2)
    draw.text((where[0], max(0, where[1] - 14)), label, fill=TEXT)
    return marked


def points(face: Image.Image, landmarks: NDArray[np.int_]) -> Image.Image:
    """Return a copy of the aligned face with its landmarks dotted."""
    marked = face.convert("RGB")
    draw = ImageDraw.Draw(marked)
    for x, y in landmarks.tolist():
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=POINT)
    return marked
