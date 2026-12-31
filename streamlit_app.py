"""The web app: upload a photo or use the webcam. Run with `make run`."""

from __future__ import annotations

import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import webrtc_streamer

from bmi import drawing
from bmi.live import FrameLabeller
from bmi.pipeline import Predictor

STUN = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


@st.cache_resource(show_spinner="Loading models")
def predictor() -> Predictor:
    return Predictor()


def show_upload(model: Predictor) -> None:
    uploaded = st.file_uploader("Upload a photo with a face", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return
    # A phone stores a portrait sideways with a tag that says so.
    photo = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    found = model.predict(photo)
    if found is None:
        st.warning("No face found.")
        st.image(photo)
        return
    st.success(f"Estimated BMI: {found.bmi:.1f}")
    st.image(drawing.box(photo, found.box, f"BMI: {found.bmi:.1f}"), caption="Detected face")
    st.image(drawing.points(found.face, found.landmarks), caption="Measured landmarks")


def show_webcam(model: Predictor) -> None:
    st.info("Allow camera access when your browser asks.")
    webrtc_streamer(
        key="bmi-live",
        video_processor_factory=lambda: FrameLabeller(model),
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration=STUN,
        async_processing=True,
    )


def main() -> None:
    st.title("BMI estimate from a face")
    st.caption(
        "A class project, not a medical tool. On its test set it was off by about 5 BMI points "
        "on average, and it saw few people who were not white."
    )
    mode = st.radio("Input", ["Upload a photo", "Webcam"])
    if mode == "Upload a photo":
        show_upload(predictor())
    else:
        show_webcam(predictor())


if __name__ == "__main__":
    main()
