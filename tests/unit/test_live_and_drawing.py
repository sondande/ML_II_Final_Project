"""The webcam labeller and the drawing, with a stand-in for the models."""

from __future__ import annotations

import av
import numpy as np
import pytest
from PIL import Image

from bmi import drawing, features, live
from bmi.pipeline import Prediction

BOX = (10, 10, 40, 40)


def prediction(bmi: float = 24.0) -> Prediction:
    face = Image.new("RGB", (300, 300))
    return Prediction(bmi, BOX, np.array([[50, 50]]), face, features.Demographics("White", "Male", "20-29"))


class Fake:
    def __init__(self, *answers: Prediction | Exception | None) -> None:
        self.answers = list(answers)
        self.calls = 0

    def predict(self, photo: Image.Image) -> Prediction | None:
        assert photo.size == (64, 48)
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def frame() -> av.VideoFrame:
    made = av.VideoFrame.from_image(Image.new("RGB", (64, 48)))
    made.pts = 7
    return made


def green_corner(out: av.VideoFrame) -> bool:
    return out.to_image().getpixel((BOX[0], BOX[3])) == drawing.BOX


def test_estimates_once_per_interval_and_labels_every_frame() -> None:
    now = [100.0]
    fake = Fake(prediction(), prediction())
    labeller = live.FrameLabeller(fake, clock=lambda: now[0])
    first = labeller.recv(frame())
    now[0] += live.INTERVAL_SECONDS - 0.1
    second = labeller.recv(frame())
    assert fake.calls == 1
    assert green_corner(first)
    assert green_corner(second)
    assert first.pts == 7
    now[0] += 0.1
    labeller.recv(frame())
    assert fake.calls == 2


def test_no_face_leaves_the_frame_alone() -> None:
    given = frame()
    assert live.FrameLabeller(Fake(None)).recv(given) is given


def test_a_failing_estimate_does_not_end_the_stream(caplog: pytest.LogCaptureFixture) -> None:
    given = frame()
    assert live.FrameLabeller(Fake(RuntimeError("boom"))).recv(given) is given
    assert "could not read this frame" in caplog.text


def test_drawing_returns_a_marked_copy() -> None:
    plain = Image.new("RGB", (64, 48))
    boxed = drawing.box(plain, BOX, "BMI: 20.0")
    dotted = drawing.points(plain, np.array([[20, 20]]))
    assert boxed.getpixel((BOX[2], BOX[3])) == drawing.BOX
    assert dotted.getpixel((20, 20)) == drawing.POINT
    assert plain.getpixel((20, 20)) == (0, 0, 0)
