"""Estimate local false alarm levels for a neural surface detector."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .discontinuity import SurfaceNet


def grow(field, peaks, shape):
    if not peaks.any():
        return np.zeros(shape, bool)
    # Zero logit is the synthetic model's equal-odds decision point.
    _, labels = cv.connectedComponents(np.uint8((field > 0) | peaks))
    selected = np.isin(labels, np.unique(labels[peaks]))
    return (
        cv.resize(np.uint8(selected), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


@dataclass
class SurfaceEnvelope:
    model: SurfaceNet
    background: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        model = SurfaceNet.learn(train, seed, steps=1000)
        maximum = np.maximum.reduce(
            [cv.blur(model.raw(im), (3, 3)) for im in train[::4]]
        )
        background = cv.dilate(maximum, np.ones((7, 7), np.uint8)).clip(0)
        result = cls(model, background, {"global": 0.0, "local": 0.0})
        for im in val:
            for k, field in result.fields(im).items():
                result.limits[k] = max(result.limits[k], float(field.max()))
        return result

    def fields(self, image):
        field = cv.blur(self.model.raw(image), (3, 3))
        return {"global": field, "local": field - self.background}

    def masks(self, image):
        fields = self.fields(image)
        return {
            name: grow(fields["global"], field > self.limits[name], image.shape[:2])
            for name, field in fields.items()
        }


def prefer_surface(logical_area, surface_area, policy):
    if policy == "fallback":
        return logical_area == 0
    if policy == "priority":
        return surface_area > 0
    if policy == "smaller":
        return logical_area == 0 or 0 < surface_area < logical_area
    if policy == "tenfold":
        return logical_area == 0 or 0 < 10 * surface_area < logical_area
    raise ValueError("Unknown fusion policy")


@dataclass
class JointComposition:
    composition: object
    surface: SurfaceEnvelope

    @classmethod
    def learn(cls, train, val, seed):
        from .shared_composition import SharedComposition

        return cls(
            SharedComposition.learn(train, val, seed),
            SurfaceEnvelope.learn(train, val, seed),
        )

    def predict(self, image, *, mode="global", policy="fallback"):
        logical = self.composition.predict(image)
        if policy == "fallback" and logical.any():
            return logical
        surface = self.surface.masks(image)[mode]
        return (
            surface if prefer_surface(logical.sum(), surface.sum(), policy) else logical
        )
