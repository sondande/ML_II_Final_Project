"""The real models, on the NASA astronaut portrait that ships with scikit-image (public domain)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import skimage.data
import streamlit
from PIL import Image
from streamlit.testing.v1 import AppTest

import streamlit_app
from bmi import __main__ as cli
from bmi.pipeline import Predictor

APP = Path(__file__).resolve().parents[2] / "streamlit_app.py"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor()


def portrait() -> Image.Image:
    return Image.fromarray(skimage.data.astronaut())  # type: ignore[no-untyped-call]


def test_a_face_gets_a_plausible_estimate(predictor: Predictor) -> None:
    found = predictor.predict(portrait())
    assert found is not None
    assert 15 < found.bmi < 45
    assert found.demographics.gender == "Female"
    left, top, right, bottom = found.box
    assert 0 <= left < right <= 512
    assert 0 <= top < bottom <= 512
    assert found.landmarks.shape == (68, 2)
    assert found.face.size == (300, 300)


def test_a_large_photo_keeps_the_box_in_its_own_pixels(predictor: Predictor) -> None:
    small = predictor.predict(portrait())
    large = predictor.predict(portrait().resize((2048, 2048)))
    assert small is not None
    assert large is not None
    assert large.box == pytest.approx([4 * v for v in small.box], abs=80)
    assert large.bmi == pytest.approx(small.bmi, abs=4)


def test_no_face_gives_none(predictor: Predictor) -> None:
    assert predictor.predict(Image.new("RGB", (256, 256), "gray")) is None


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    photo, blank = tmp_path / "face.png", tmp_path / "blank.png"
    portrait().save(photo)
    Image.new("RGB", (256, 256)).save(blank)
    assert cli.main([str(photo)]) == 0
    assert "bmi" in json.loads(capsys.readouterr().out)
    assert cli.main([str(blank)]) == 1
    assert "no face found" in capsys.readouterr().out


def test_a_photo_tagged_as_sideways_is_turned_upright(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to show"
    photo = tmp_path / "sideways.jpg"
    portrait().rotate(90, expand=True).save(photo, exif=exif)
    assert cli.main([str(photo)]) == 0
    assert "bmi" in capsys.readouterr().out


@pytest.mark.parametrize(("content", "shown"), [("face", "success"), ("blank", "warning"), (None, None)])
def test_upload_shows_the_answer(
    predictor: Predictor, monkeypatch: pytest.MonkeyPatch, content: str | None, shown: str | None
) -> None:
    said: list[str] = []
    uploaded = None
    if content:
        uploaded = io.BytesIO()
        (portrait() if content == "face" else Image.new("RGB", (64, 64))).save(uploaded, "PNG")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *_a, **_k: uploaded)
    monkeypatch.setattr(streamlit, "success", lambda *_a: said.append("success"))
    monkeypatch.setattr(streamlit, "warning", lambda *_a: said.append("warning"))
    monkeypatch.setattr(streamlit, "image", lambda *_a, **_k: None)
    streamlit_app.show_upload(predictor)
    assert said == ([shown] if shown else [])


def test_webcam_gives_each_stream_its_own_labeller(
    predictor: Predictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: dict[str, object] = {}
    monkeypatch.setattr(streamlit_app, "webrtc_streamer", lambda **kwargs: given.update(kwargs))
    streamlit_app.show_webcam(predictor)
    factory = given["video_processor_factory"]
    assert callable(factory)
    assert factory() is not factory()


def test_the_page_renders_without_errors() -> None:
    page = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not page.exception
    assert page.title[0].value == "BMI estimate from a face"
    assert page.radio[0].options == ["Upload a photo", "Webcam"]


@pytest.mark.parametrize(("choice", "called"), [("Upload a photo", "upload"), ("Webcam", "webcam")])
def test_the_chosen_input_is_shown(monkeypatch: pytest.MonkeyPatch, choice: str, called: str) -> None:
    shown: list[str] = []
    monkeypatch.setattr(streamlit, "radio", lambda *_a: choice)
    monkeypatch.setattr(streamlit_app, "predictor", lambda: None)
    monkeypatch.setattr(streamlit_app, "show_upload", lambda _m: shown.append("upload"))
    monkeypatch.setattr(streamlit_app, "show_webcam", lambda _m: shown.append("webcam"))
    streamlit_app.main()
    assert shown == [called]
