"""Cross-check uncertain counts against component interiors and local contrast."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .core_inventory_check import inspect
from .nested import CountNet
from .patch_origin import appearances


def dark(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return cv.blur(gray, (51, 51))


def spot(image, row, radius):
    """Measure a dark center against eight directions on an interior ring."""
    d = max(2, round(radius / 4))
    half = 3 * d
    side = 2 * (half + d) + 1
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    gray = cv.GaussianBlur(gray, (0, 0), d / 5)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    inside = xx**2 + yy**2 < half**2
    best = (-np.inf, None)
    for x, y in row[:-1, :2]:
        crop = cv.getRectSubPix(gray, (side, side), (float(x), float(y)))
        center = crop[d:-d, d:-d]
        ring = []
        for t in np.arange(8) * np.pi / 4:
            i, j = d + round(d * np.sin(t)), d + round(d * np.cos(t))
            ring.append(crop[i : i + 2 * half + 1, j : j + 2 * half + 1] - center)
        field = np.partition(np.stack(ring), 1, axis=0)[1]
        field[~inside] = -np.inf
        v, u = np.unravel_index(field.argmax(), field.shape)
        if field[v, u] > best[0]:
            best = float(field[v, u]), (round(x + u - half), round(y + v - half))
    return best


@dataclass
class CoreSurface:
    detector: object
    radius: float
    net: object
    floor: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, detector, radius, seed):
        floor = dark(train[0])
        samples = []
        for im in train:
            np.minimum(floor, dark(im), out=floor)
            samples.append(
                appearances(im, np.column_stack(detector.locate(im)), radius / 2)
            )
        with torch.random.fork_rng(devices=[]):
            net = CountNet.discover(np.stack(samples), seed)
        peaks = []
        shadow = []
        for im in val:
            peaks.append(spot(im, np.column_stack(detector.locate(im)), radius)[0])
            shadow.append(float((floor - dark(im)).max()))
        return cls(
            detector,
            radius,
            net,
            floor,
            {
                "spot": np.quantile(peaks, [0.5, 0.95, 0.99, 1]).tolist(),
                "dark": max(shadow),
            },
        )

    def shadow(self, image):
        difference = self.floor - dark(image)
        t = self.limits["dark"]
        above = difference > t
        if not above.any():
            return None
        _, labels = cv.connectedComponents(np.uint8(difference > t / 2))
        return np.isin(labels, np.unique(labels[above]))

    def masks(self, image):
        row = np.column_stack(self.detector.locate(image))
        value, point = spot(image, row, self.radius)
        result = {}
        for name, t in zip(
            ("median", "q95", "q99", "max"), self.limits["spot"], strict=True
        ):
            if value > t:
                result[name] = (
                    cv.circle(
                        np.zeros(image.shape[:2], np.uint8),
                        point,
                        max(2, round(self.radius / 4)),
                        1,
                        -1,
                    )
                    > 0
                )
        shadow = self.shadow(image)
        if shadow is not None:
            result["shadow"] = shadow
        return result

    def core(self, image, row):
        return inspect(self.net, appearances(image, row, self.radius / 2))


def uncertain_surplus(model, image, row, prior):
    inv = model.inventory
    event = inv.predict(image, row)
    if event is None:
        return False
    mask, margin = event
    return (
        0.5 * inv.net.limit <= margin < inv.net.limit
        and not mask[inv.region].all()
        and np.array_equal(mask, prior)
    )


def unsupported(core):
    return core is not None and (not core[0] or core[1] < 0.5)


@dataclass
class CoreInspector:
    prior: object
    model: object
    local: CoreSurface | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .color_distance import SharedInspector
        from .overhang import OverhangInspector

        prior = OverhangInspector.learn(train, val, seed)
        if prior.route != "material":
            return cls(prior, None, None)
        shared = prior
        while not isinstance(shared, SharedInspector):
            shared = shared.prior
        model = shared.detector.composition.model
        return cls(
            prior,
            model,
            CoreSurface.learn(train, val, model.detector, model.inventory.radius, seed),
        )

    def evidence(self, image, prior):
        masks = self.local.masks(image)
        weak = False
        shortage = False
        if prior.any():
            row = np.column_stack(self.model.detector.locate(image))
            weak = bool(uncertain_surplus(self.model, image, row, prior))
            if "shadow" in masks and not (prior & masks["shadow"]).any():
                missing = self.model.origin.masks(image).get("missing")
                shortage = bool(missing is not None and np.array_equal(prior, missing))
        return masks, weak, shortage

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.local is None or not prior.any():
            return prior
        masks, weak, shortage = self.evidence(image, prior)
        if shortage:
            return masks["shadow"]
        if weak:
            row = np.column_stack(self.model.detector.locate(image))
            if unsupported(self.local.core(image, row)):
                return masks.get("median", np.zeros_like(prior)) & prior
        return prior
