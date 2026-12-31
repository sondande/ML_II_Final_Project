"""The feature row must match training. These orders were read from the training notebook."""

from __future__ import annotations

import numpy as np
import pytest

from bmi import features


def logits(race: int, gender: int, age: int) -> features.FloatArray:
    out = np.zeros(features.FAIRFACE_OUTPUTS, dtype=np.float32)
    out[race] = out[7 + gender] = out[9 + age] = 1
    return out


def face() -> np.ndarray:
    """68 landmarks on a line, so every distance is the difference of two indexes."""
    return np.array([(i, 0) for i in range(68)])


def tail(who: features.Demographics) -> dict[str, float]:
    row = features.assemble(np.zeros(512, np.float32), np.zeros(11, np.float32), who)[0]
    return {name: float(value) for name, value in zip(features.FEATURE_NAMES, row, strict=True) if value}


def test_the_row_has_the_535_columns_the_regressor_expects() -> None:
    assert len(features.FEATURE_NAMES) == 535
    assert features.FEATURE_NAMES[512:523] == features.LANDMARK_COLUMNS
    assert features.FEATURE_NAMES[523:] == (
        *("race_Black", "race_East Asian", "race_Latino_Hispanic", "race_White"),
        *("gender_Female", "gender_Male"),
        *("age_10-19", "age_20-29", "age_3-9", "age_30-39", "age_40-49", "age_50-59"),
    )


@pytest.mark.parametrize(
    ("race", "column"),
    [(0, "race_White"), (1, "race_Black"), (2, "race_Latino_Hispanic"), (3, "race_East Asian")],
)
def test_each_race_lands_in_its_training_column(race: int, column: str) -> None:
    assert column in tail(features.demographics(logits(race, 0, 3)))


@pytest.mark.parametrize(("gender", "column"), [(0, "gender_Male"), (1, "gender_Female")])
def test_each_gender_lands_in_its_training_column(gender: int, column: str) -> None:
    assert column in tail(features.demographics(logits(0, gender, 3)))


@pytest.mark.parametrize(("age", "column"), [(1, "age_3-9"), (2, "age_10-19"), (3, "age_20-29")])
def test_each_age_lands_in_its_training_column(age: int, column: str) -> None:
    assert column in tail(features.demographics(logits(0, 0, age)))


def test_a_category_training_never_saw_sets_no_column() -> None:
    who = features.demographics(logits(5, 0, 8))
    assert (who.race, who.age) == ("Indian", "70+")
    assert tail(who) == {"gender_Male": 1.0}


def test_landmark_distances_and_ratios() -> None:
    measured = dict(zip(features.LANDMARK_COLUMNS, features.landmark_features(face()), strict=True))
    assert measured["jaw_width"] == 16
    assert measured["face_height"] == 19
    assert measured["face_width_to_height"] == pytest.approx(16 / 19)
    assert measured["mouth_to_nose_ratio"] == pytest.approx(6 / 4)


def test_a_ratio_over_zero_is_zero() -> None:
    measured = features.landmark_features(np.zeros((68, 2), dtype=int))
    assert not measured.any()


def test_the_embedding_comes_first() -> None:
    row = features.assemble(
        np.arange(512, dtype=np.float32),
        np.zeros(11, np.float32),
        features.demographics(logits(0, 0, 3)),
    )
    assert row.shape == (1, 535)
    assert row[0, 511] == 511


def test_wrong_shapes_are_refused() -> None:
    who = features.demographics(logits(0, 0, 3))
    with pytest.raises(ValueError, match="535"):
        features.assemble(np.zeros(10, np.float32), np.zeros(11, np.float32), who)
    with pytest.raises(ValueError, match="68"):
        features.landmark_features(np.zeros((5, 2), dtype=int))
    with pytest.raises(ValueError, match="18"):
        features.demographics(np.zeros(4, np.float32))
