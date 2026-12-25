"""Use the texture around predicted gaps to recover small damaged regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .length_surface import LengthSurface


def candidates(image, outline):
    labels, scores = outline.fields(image)["learned"]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    detail = cv.absdiff(gray, cv.GaussianBlur(gray, (7, 7), 1.5))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    for index in np.flatnonzero(scores > 1):
        mask = labels == index
        band = (cv.dilate(np.uint8(mask), kernel) > 0) & ~mask
        if band.any():
            roughness = float(detail[band].mean())
            yield float(scores[index] * roughness**4), mask


def grow(mask):
    return cv.dilate(np.uint8(mask), np.ones((7, 7), "uint8")) > 0


def combine(prior, old, detected, spare):
    """Distinguish isolated gap predictions from scenes with independent alarms."""
    single = np.array_equal(prior, old)
    selected = detected if single else prior
    expanded = grow(detected) if single else prior
    replace = (
        not single
        and detected.any()
        and old.any()
        and np.array_equal(prior, old | spare)
        and spare.any()
    )
    resolved = grow(detected) if replace else expanded
    return {
        "prior": prior,
        "selected": selected,
        "expanded": expanded,
        "resolved": resolved,
    }


@dataclass
class GapTexture:
    prior: LengthSurface
    limit: float | None = None

    @property
    def outline(self):
        return self.prior.prior.prior.prior.prior.outline

    @classmethod
    def learn(cls, train, val, seed=42):
        model = cls(LengthSurface.learn(train, val, seed))
        if model.outline is not None:
            model.limit = max(
                (
                    score
                    for split in (train, val)
                    for im in split
                    for score, _ in candidates(im, model.outline)
                ),
                default=0.0,
            )
        return model

    def masks(self, image):
        before = self.prior.predict(image)
        blank = np.zeros_like(before)
        if self.limit is None:
            return dict.fromkeys(("prior", "selected", "expanded", "resolved"), before)
        detected = blank.copy()
        for score, mask in candidates(image, self.outline):
            if score > self.limit:
                detected |= mask
        old = self.outline.masks(image)["guarded"]
        spare = blank
        if old.any() and detected.any() and not np.array_equal(old, before):
            logical = self.prior.logical
            row = np.column_stack(logical.detector.locate(image))
            result = logical.base.masks(image, row)
            if not result["length"].any():
                spare = result["ranked"]
        return combine(before, old, detected, spare)

    def predict(self, image):
        return self.masks(image)["resolved"]
