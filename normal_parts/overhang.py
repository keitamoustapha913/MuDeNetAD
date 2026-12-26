"""Look for unfamiliar objects extending into normally uncolored space."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def saturation(image):
    return cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]


def field(image):
    return cv.blur(saturation(image).astype("f"), (15, 15))


def circles(image, span):
    channel = cv.GaussianBlur(saturation(image), (9, 9), 2)
    found = cv.HoughCircles(
        channel,
        cv.HOUGH_GRADIENT,
        1.25,
        max(1, span / 4),
        param1=55,
        param2=30,
        minRadius=max(1, span // 3),
        maxRadius=span,
    )
    return [] if found is None else np.rint(found[0]).astype(int).tolist()


def features(image, x, y, r):
    patch = cv.getRectSubPix(image, (2 * r, 2 * r), (x, y))
    patch = cv.resize(patch, (32, 32), interpolation=cv.INTER_AREA)
    yy, xx = np.indices((32, 32))
    pixels = cv.cvtColor(patch, cv.COLOR_BGR2LAB)[
        (yy - 15.5) ** 2 + (xx - 15.5) ** 2 < 14**2
    ]
    return np.percentile(pixels, [10, 50, 90], axis=0).flatten()


def references(images):
    for image in images:
        size = max(image.shape[:2])
        channel = cv.GaussianBlur(saturation(image), (9, 9), 2)
        found = cv.HoughCircles(
            channel,
            cv.HOUGH_GRADIENT,
            1.25,
            round(0.07 * size),
            param1=55,
            param2=30,
            minRadius=size // 20,
            maxRadius=size // 5,
        )
        if found is not None:
            for circle in np.rint(found[0]).astype(int).tolist()[:10]:
                yield features(image, *circle)


@dataclass
class Overhang:
    ceiling: np.ndarray
    bank: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        ceiling = field(train[0])
        for image in train[1:]:
            np.maximum(ceiling, field(image), out=ceiling)
        model = cls(ceiling, np.array(list(references(train[::4]))), {})
        area = max(model.spill(image)[0] for image in val)
        if not model.bank.size:
            return None
        distances = [model.distance(v) for v in references(val)]
        if not distances:
            return None
        model.limits = {
            "area": area,
            "distance": np.quantile(distances, [0.9, 0.95, 0.99, 1]).tolist(),
        }
        return model

    def distance(self, v):
        return float(np.linalg.norm(self.bank - v, axis=1).min())

    def spill(self, image):
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(field(image) - self.ceiling > 20)
        )
        if len(stats) == 1:
            return 0, None, 0
        j = np.argmax(stats[1:, 4]) + 1
        return int(stats[j, 4]), labels == j, int(max(stats[j, 2:4]))

    def masks(self, image):
        area, spill, span = self.spill(image)
        if area <= self.limits["area"]:
            return {}
        yy, xx = np.where(spill)
        for x, y, r in circles(image, span):
            if np.mean((xx - x) ** 2 + (yy - y) ** 2 <= r * r) < 0.5:
                continue
            mask = cv.circle(np.zeros(spill.shape, np.uint8), (x, y), r, 1, -1) > 0
            distance = self.distance(features(image, x, y, r))
            return {
                "shape": mask,
                **{
                    name: mask
                    for name, t in zip(
                        ("q90", "q95", "q99", "max"),
                        self.limits["distance"],
                        strict=True,
                    )
                    if distance > t
                },
            }
        return {}


@dataclass
class OverhangInspector:
    prior: object
    local: Overhang | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .spin import SpinInspector

        prior = SpinInspector.learn(train, val, seed)
        return cls(
            prior, Overhang.learn(train, val) if prior.route == "material" else None
        )

    def predict(self, image):
        if self.local is not None:
            proposal = self.local.masks(image).get("q95")
            if proposal is not None:
                return proposal
        return self.prior.predict(image)
