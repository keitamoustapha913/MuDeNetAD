"""Localize an overabundance of related colors relative to whole normal images."""

import json
import lzma
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import uniform_filter

from .data import load_normals
from .fine_surface_check import evaluate_detector


def codes(image):
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype(np.int32))
    light = g // 16
    blue = np.clip((b - g + 33) // 2, 0, 31)
    red = np.clip((r - g + 33) // 2, 0, 31)
    return (light * 32 + blue) * 32 + red


def spectrum(index):
    counts = (
        np.bincount(index.ravel(), minlength=16 * 32 * 32)
        .astype("f")
        .reshape(16, 32, 32)
    )
    return np.sqrt(
        np.maximum(0, uniform_filter(counts, size=3, mode="constant").ravel() * 27)
    )


def grow(score, peak, fraction):
    if peak <= 0 or score.max() <= peak:
        return None
    _, labels = cv.connectedComponents(np.uint8(score > peak * fraction))
    return np.isin(labels, np.unique(labels[score > peak]))


@dataclass
class Abundance:
    high: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        high = np.maximum.reduce([spectrum(codes(im)) for im in train])
        model = cls(high, {})
        peaks = [[float(f.max()) for f in model.fields(im)] for im in val]
        model.limits["peaks"] = np.max(peaks, 0).tolist()
        return model

    def fields(self, image):
        index = codes(image)
        raw = np.maximum(spectrum(index) - self.high, 0)[index]
        return [cv.blur(raw, (n, n)) for n in (3, 7, 15)]

    def masks(self, image):
        out = {}
        maps = self.fields(image)
        for i, (score, peak) in enumerate(zip(maps, self.limits["peaks"], strict=True)):
            for factor in (1, 1.5, 2):
                for width in (0.25, 0.5):
                    mask = grow(score, peak * factor, width)
                    if mask is None:
                        continue
                    key = f"{i}_{factor}_{width}"
                    out[key] = mask
                    out[key + "_core"] = mask & (maps[0] > self.limits["peaks"][0] / 4)
        return out


class RelativeAbundance(Abundance):
    def fields(self, image):
        index = codes(image)
        raw = (np.maximum(spectrum(index) - self.high, 0) / (1 + self.high))[index]
        return [cv.blur(raw, (n, n)) for n in (3, 7, 15)]


if __name__ == "__main__":
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    detector = RelativeAbundance if "--relative" in sys.argv[3:] else Abundance
    model = detector.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation"))
    )
    record = evaluate_detector(root, model)
    with lzma.open(sys.argv[2], "xt") as stream:
        json.dump(record, stream, allow_nan=False)
