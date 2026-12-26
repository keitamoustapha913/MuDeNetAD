"""Measure connected color deviations relative to entire good photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .color_distance import ColorCore


def evidence(fields, limits):
    relative = np.maximum.reduce(
        [f / max(t, 1e-6) for f, t in zip(fields, limits, strict=True)]
    )
    count, labels = cv.connectedComponents(np.uint8(relative > 0.5))
    excess = np.maximum(relative - 0.5, 0)
    mass = np.bincount(labels.ravel(), weights=excess.ravel() ** 2, minlength=count)
    mass[0] = 0
    peak = float(relative.max())
    return float(mass.max()), peak


@dataclass
class ColorMassGate:
    detector: ColorCore
    limits: dict

    @classmethod
    def learn(cls, train, val):
        detector = ColorCore.learn(train, val)
        if detector is None:
            return None
        bounds = detector.limits["1.0"]
        scores = [evidence(detector.fields(im), bounds) for im in val]
        return cls(
            detector, {"color": bounds, "mass": float(max(s[0] for s in scores))}
        )

    def masks(self, image):
        fields = self.detector.fields(image)
        mass, peak = evidence(fields, self.limits["color"])
        if peak <= 1:
            return {}
        out = {}
        for m, flag in (
            ("visible", True),
            ("mass", mass > self.limits["mass"]),
            ("double", mass > 2 * self.limits["mass"]),
            ("peak", peak > 1.5),
            ("strong", peak > 2),
        ):
            if flag:
                out[m] = (
                    self.detector.masks(image)["quarter"] if not out else out["visible"]
                )
        return out


@dataclass
class PeakInspector:
    """Apply the same normalized peak check to every remaining empty prediction."""

    prior: object
    colors: ColorCore | None

    @classmethod
    def learn(cls, train, val, seed):
        from .color_distance import SharedInspector

        prior = SharedInspector.learn(train, val, seed)
        colors = (
            prior.detector.color
            if prior.route == "repeated"
            else ColorCore.learn(train, val)
        )
        return cls(prior, colors)

    @property
    def route(self):
        return self.prior.route

    def primary(self, image):
        return (
            self.prior.detector.primary(image)
            if self.route == "repeated"
            else self.prior.predict(image)
        )

    def predict(self, image):
        primary = self.primary(image)
        if primary.any() or self.colors is None:
            return primary
        fields = self.colors.fields(image)
        _, peak = evidence(fields, self.colors.limits["1.0"])
        return self.colors.masks(image)["quarter"] if peak > 1.5 else primary
