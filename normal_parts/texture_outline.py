"""Use independent component registration to outline a neural texture alarm."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .mobile_texture import features
from .scale_match import ScaleScan
from .texture_residual import TextureResidual, hull


def refine(image, responses, limit, radius):
    neural_score, neural = responses["neural"]
    blank = np.zeros_like(neural)
    if neural_score <= limit:
        return dict.fromkeys(("neural", "registered", "closed", "core"), blank)
    original = hull(neural)
    score, local = responses["local"]
    if score <= limit or not np.any(original & local):
        return dict.fromkeys(("neural", "registered", "closed", "core"), original)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (round(radius) | 1,) * 2)
    closed = cv.morphologyEx(np.uint8(local), cv.MORPH_CLOSE, kernel)
    _, grad = features(image)
    core = local & (grad > 20)
    return {
        "neural": original,
        "registered": hull(local),
        "closed": cv.dilate(closed, np.ones((3, 3), "uint8")) > 0,
        "core": hull(core) if core.any() else original,
    }


@dataclass
class TextureScan:
    prior: ScaleScan
    texture: TextureResidual | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = ScaleScan.learn(train, val, seed)
        scan = prior.prior.scan
        texture = None
        if scan.route == "mobile":
            texture = TextureResidual.learn(train, val, scan.detector, scan.base, seed)
        return cls(prior, texture)

    def masks(self, image):
        before = self.prior.predict(image)
        if self.texture is None or before.any():
            return dict.fromkeys(("neural", "registered", "closed", "core"), before)
        detector = self.prior.prior.scan.detector
        row = np.column_stack(detector.locate(image))
        responses = self.texture.responses(image, row)
        return refine(
            image,
            responses,
            self.texture.limits["neural"],
            self.texture.mobile.length.radius,
        )

    def predict(self, image):
        return self.masks(image)["core"]
