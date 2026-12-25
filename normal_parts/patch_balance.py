"""Check whether a patch remains unusual after correcting global color variation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .patch_compatibility import LocalCompatibility
from .surface_envelope import grow


def moments(image):
    mean, std = cv.meanStdDev(image)
    return np.stack((mean.ravel(), std.ravel())).astype("f")


def balance(image, reference):
    mean, std = moments(image)
    target, spread = reference
    return np.clip(
        (image.astype("f") - mean) * (spread / np.maximum(std, 1)) + target, 0, 255
    )


@dataclass
class BalancedPatches:
    patches: LocalCompatibility
    reference: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        patches = LocalCompatibility.learn(train, val, seed, jitter=3)
        obj = cls(patches, np.median([moments(im) for im in train], axis=0), {})
        peaks = np.stack(
            [
                [(f - patches.baseline).max() for f in obj.fields(im).values()]
                for im in val
            ]
        )
        obj.limits = dict(
            zip(
                ("raw", "balanced", "both"),
                map(float, np.quantile(peaks, 0.98, axis=0)),
                strict=True,
            )
        )
        return obj

    def fields(self, image):
        raw = self.patches.model.field(image)
        normalized = self.patches.model.field(balance(image, self.reference))
        return {"raw": raw, "balanced": normalized, "both": np.minimum(raw, normalized)}

    def masks(self, image):
        result = {}
        base = self.patches.baseline
        for key, f in self.fields(image).items():
            score = f - base
            result[key] = grow(
                f - 0.5 * base, score > self.limits[key], image.shape[:2]
            )
            if key == "both":
                result["stable"] = grow(
                    f - 0.5 * base, score > self.limits["raw"], image.shape[:2]
                )
                result["core"] = grow(
                    score - self.limits["raw"] * 0.5,
                    score > self.limits["raw"],
                    image.shape[:2],
                )
        return result
