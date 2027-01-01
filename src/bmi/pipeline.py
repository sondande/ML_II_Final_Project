"""From a photo to a BMI estimate, preparing the face the same way training did."""

from __future__ import annotations

from dataclasses import dataclass

import dlib
import numpy as np
import torch
import xgboost
from facenet_pytorch import MTCNN, InceptionResnetV1
from numpy.typing import NDArray
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet34

from bmi import assets, features

# FairFace's own preparation: shrink to 800 pixels, then cut a 300 pixel aligned face with a margin.
MAX_SIDE = 800
CHIP_SIZE = 300
CHIP_PADDING = 0.25
# The face aligner's answer moves with the size of the photo. The browser app has to shrink large
# photos to fit in a phone's memory, so both shrink to the same size (research/0002).
ALIGN_SIDE = 1600

FAIRFACE_INPUT = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


@dataclass(frozen=True)
class Prediction:
    bmi: float
    box: tuple[int, int, int, int]
    """Left, top, right, bottom of the face, in the photo's own pixels."""
    landmarks: NDArray[np.int_]
    """The 68 points on the aligned face, not on the photo."""
    face: Image.Image
    """The aligned face the measurements were taken from."""
    demographics: features.Demographics


class Predictor:
    """Loads every model once. Loading takes a few seconds, and one prediction about one more."""

    def __init__(self) -> None:
        self._detect = dlib.get_frontal_face_detector()
        self._shape = dlib.shape_predictor(str(assets.LANDMARKS.verified()))
        assets.fetch_embedding()
        with assets.full_unpickling():
            self._align = MTCNN(image_size=160, margin=20, device="cpu")
            self._embed = InceptionResnetV1(pretrained="vggface2").eval()
        self._fairface = resnet34(weights=None)
        self._fairface.fc = torch.nn.Linear(self._fairface.fc.in_features, features.FAIRFACE_OUTPUTS)
        # An old format that needs full unpickling. The hash check above it is what makes that safe.
        state = torch.load(assets.FAIRFACE.verified(), map_location="cpu", weights_only=False)  # nosec B614
        self._fairface.load_state_dict(state)
        self._fairface.eval()
        self._regressor = xgboost.Booster()
        self._regressor.load_model(assets.REGRESSOR.verified())

    def predict(self, photo: Image.Image) -> Prediction | None:
        """Return the estimate for the most prominent face, or None when no face is found."""
        photo = photo.convert("RGB")
        small = photo.copy()
        small.thumbnail((MAX_SIDE, MAX_SIDE))
        pixels = np.array(small)
        found = self._detect(pixels, 1)
        large = photo.copy()
        large.thumbnail((ALIGN_SIDE, ALIGN_SIDE))
        aligned = self._align(large)
        if not found or aligned is None:
            return None
        face = max(found, key=lambda rect: rect.area())
        chip = dlib.get_face_chip(pixels, self._shape(pixels, face), size=CHIP_SIZE, padding=CHIP_PADDING)
        on_chip = self._detect(chip, 1)
        if not on_chip:
            return None
        points = np.array([(p.x, p.y) for p in self._shape(chip, on_chip[0]).parts()])
        chip_image = Image.fromarray(chip)
        with torch.no_grad():
            logits = self._fairface(FAIRFACE_INPUT(chip_image).unsqueeze(0))[0].numpy()
            embedding = self._embed(aligned.unsqueeze(0))[0].numpy()
        who = features.demographics(logits)
        row = features.assemble(embedding, features.landmark_features(points), who)
        scale = photo.width / small.width
        box = (
            max(0, round(face.left() * scale)),
            max(0, round(face.top() * scale)),
            min(photo.width, round(face.right() * scale)),
            min(photo.height, round(face.bottom() * scale)),
        )
        return Prediction(float(self._regressor.inplace_predict(row)[0]), box, points, chip_image, who)
