"""Build the 535 numbers the regressor was trained on. The order here is the order in training.

The source is `notebooks/Final_Model_Train.ipynb`: 512 face-embedding values, then the eleven
measurements of `docs/feature-extraction/landmark_feature_extraction.py`, then the one-hot columns
that `pandas.get_dummies` made, which are in alphabetical order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

EMBEDDING_SIZE = 512

# Each distance is between two of dlib's 68 landmarks.
DISTANCES: dict[str, tuple[int, int]] = {
    "jaw_width": (0, 16),
    "face_height": (8, 27),
    "cheekbone_width": (1, 15),
    "nose_width": (31, 35),
    "mouth_width": (48, 54),
    "mouth_height": (51, 57),
    "eye_distance": (39, 42),
    "left_eye_width": (36, 39),
    "right_eye_width": (42, 45),
}
RATIOS: dict[str, tuple[str, str]] = {
    "face_width_to_height": ("jaw_width", "face_height"),
    "mouth_to_nose_ratio": ("mouth_width", "nose_width"),
}
LANDMARK_COLUMNS = (*DISTANCES, *RATIOS)

# What each FairFace output means, in the order the network gives them (FairFace `predict.py`).
FAIRFACE_RACES = (
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
)
FAIRFACE_GENDERS = ("Male", "Female")
FAIRFACE_AGES = ("0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+")
FAIRFACE_OUTPUTS = len(FAIRFACE_RACES) + len(FAIRFACE_GENDERS) + len(FAIRFACE_AGES)

# The categories the training data held. Any other prediction leaves its columns all zero.
TRAINED_RACES = ("Black", "East Asian", "Latino_Hispanic", "White")
TRAINED_GENDERS = ("Female", "Male")
TRAINED_AGES = ("10-19", "20-29", "3-9", "30-39", "40-49", "50-59")

FEATURE_NAMES: tuple[str, ...] = (
    *(f"embedding_{i}" for i in range(EMBEDDING_SIZE)),
    *LANDMARK_COLUMNS,
    *(f"race_{name}" for name in TRAINED_RACES),
    *(f"gender_{name}" for name in TRAINED_GENDERS),
    *(f"age_{name}" for name in TRAINED_AGES),
)


@dataclass(frozen=True)
class Demographics:
    """What FairFace guessed. The regressor takes these as inputs."""

    race: str
    gender: str
    age: str


def demographics(logits: FloatArray) -> Demographics:
    """Read FairFace's 18 outputs: seven races, then two genders, then nine ages."""
    if logits.shape != (FAIRFACE_OUTPUTS,):
        raise ValueError(f"FairFace gives {FAIRFACE_OUTPUTS} values, not {logits.shape}")
    races, genders = len(FAIRFACE_RACES), len(FAIRFACE_GENDERS)
    return Demographics(
        race=FAIRFACE_RACES[int(logits[:races].argmax())],
        gender=FAIRFACE_GENDERS[int(logits[races : races + genders].argmax())],
        age=FAIRFACE_AGES[int(logits[races + genders :].argmax())],
    )


def landmark_features(points: NDArray[np.int_]) -> FloatArray:
    """Measure a face from its 68 landmarks, given as (x, y) pixels on the aligned face."""
    if points.shape != (68, 2):
        raise ValueError(f"expected 68 (x, y) landmarks, not {points.shape}")
    values = {name: float(np.linalg.norm(points[a] - points[b])) for name, (a, b) in DISTANCES.items()}
    for name, (top, bottom) in RATIOS.items():
        values[name] = values[top] / values[bottom] if values[bottom] else 0.0
    return np.array([values[name] for name in LANDMARK_COLUMNS], dtype=np.float32)


def one_hot(value: str, columns: tuple[str, ...]) -> FloatArray:
    return np.array([value == column for column in columns], dtype=np.float32)


def assemble(embedding: FloatArray, landmarks: FloatArray, who: Demographics) -> FloatArray:
    """Return one row for the regressor, shaped (1, 535)."""
    row = np.concatenate(
        [
            embedding.astype(np.float32).ravel(),
            landmarks,
            one_hot(who.race, TRAINED_RACES),
            one_hot(who.gender, TRAINED_GENDERS),
            one_hot(who.age, TRAINED_AGES),
        ]
    )
    if row.size != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, not {row.size}")
    return row.reshape(1, -1)
