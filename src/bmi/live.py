"""Labels webcam frames, estimating only every few seconds because one estimate takes about a second."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Protocol

import av
from PIL import Image
from streamlit_webrtc import VideoProcessorBase

from bmi import drawing
from bmi.pipeline import Prediction

INTERVAL_SECONDS = 5.0
log = logging.getLogger(__name__)


class SupportsPredict(Protocol):
    def predict(self, photo: Image.Image) -> Prediction | None: ...


class FrameLabeller(VideoProcessorBase):
    """One per webcam stream. It keeps the last answer and draws it on the frames in between."""

    def __init__(self, predictor: SupportsPredict, clock: Callable[[], float] = time.monotonic) -> None:
        self._predictor = predictor
        self._clock = clock
        self._last: Prediction | None = None
        self._due = float("-inf")

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        photo = frame.to_image()
        now = self._clock()
        if now >= self._due:
            self._due = now + INTERVAL_SECONDS
            try:
                self._last = self._predictor.predict(photo)
            except Exception:  # one bad frame must not end the stream
                log.exception("could not read this frame")
                self._last = None
        if self._last is None:
            return frame
        marked = drawing.box(photo, self._last.box, f"BMI: {self._last.bmi:.1f}")
        labelled = av.VideoFrame.from_image(marked)
        labelled.pts, labelled.time_base = frame.pts, frame.time_base
        return labelled
