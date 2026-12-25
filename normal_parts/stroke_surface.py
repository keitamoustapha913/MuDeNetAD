"""Learn to localize narrow changes of appearance in normal surface crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .agreement_calibration import levels
from .discontinuity import SurfaceNet, corrupt
from .patch_agreement import grow

WIDTHS = (1, 3, 7, 13)


def stroke(crop, rng):
    n = len(crop)
    alpha = np.zeros((n, n), "f")
    center = tuple(rng.integers(n // 4, n * 3 // 4, size=2).tolist())
    length = int(rng.integers(6, n))
    width = int(rng.integers(1, min(9, length)))
    cv.ellipse(alpha, center, (length, width), rng.uniform(0, 180), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(alpha, (9, 9), rng.uniform(0.4, 2)) * rng.uniform(
        0.35, 0.95
    )
    mode = rng.integers(3)
    if mode == 0:
        altered = crop.astype("f") * rng.uniform(0.1, 0.65)
    elif mode == 1:
        altered = np.full((1, 1, 3), rng.uniform(15, 240))
    else:
        altered = rng.uniform(0, 255, size=3)
    return (crop + (altered - crop.astype("f")) * alpha[..., None]).astype(
        "uint8"
    ), alpha


def fields(net, image):
    raw = net.raw(image)
    return [cv.blur(raw, (width, width)) for width in WIDTHS]


@dataclass
class StrokeSurface:
    net: SurfaceNet
    limits: dict

    @classmethod
    def learn(cls, train, val, seed, *, broad=False):
        net = SurfaceNet.learn(
            train, seed, steps=1100, damage=corrupt if broad else stroke
        )
        return cls.calibrate(net, train, val)

    @classmethod
    def calibrate(cls, net, train, val):
        def peaks(batch):
            return np.stack([[f.max() for f in fields(net, im)] for im in batch])

        return cls(net, levels(peaks(train), peaks(val)))

    def masks(self, image):
        result = {}
        maps = fields(self.net, image)
        for j, field in enumerate(maps):
            for mode, thresholds in self.limits.items():
                if field.max() > thresholds[j]:
                    result[f"{mode}_{WIDTHS[j]}"] = grow(
                        field, thresholds[j], image.shape[:2]
                    )
                    if mode == "all":
                        for level in (0, 1):
                            keep = cv.resize(maps[0], image.shape[1::-1]) > level
                            result[f"trim{level}_{WIDTHS[j]}"] = (
                                result[f"{mode}_{WIDTHS[j]}"] & keep
                            )
        return result


def supported(masks):
    """Require a mid-scale alarm with a sharp peak or sustained wider response."""
    return "all_7" in masks and ("held_1" in masks or "all_13" in masks)


def choose(masks, rule="adaptive"):
    if not supported(masks):
        return None
    if rule == "adaptive":
        # Without a sharp peak, restrict growth to confident local predictions.
        rule = "all" if "held_1" in masks else "trim1"
    return masks.get(f"{rule}_7")


@dataclass
class StrokeContext:
    prior: object
    narrow: StrokeSurface
    broad: StrokeSurface

    @classmethod
    def learn(cls, train, val, seed=42):
        from .span_step import StepContext

        return cls(
            StepContext.learn(train, val, seed),
            StrokeSurface.learn(train, val, seed),
            StrokeSurface.learn(train, val, seed, broad=True),
        )

    def predict(self, image):
        before = self.prior.predict(image)
        if before.any():
            return before
        for model, rule in ((self.narrow, "adaptive"), (self.broad, "trim1")):
            masks = {k: v for k, v in model.masks(image).items() if v.any()}
            candidate = choose(masks, rule)
            if candidate is not None:
                return candidate
        return before
