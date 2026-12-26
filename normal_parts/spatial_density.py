"""Standardize patch surprise using the spatial variability of good photographs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .patch_density import PatchDensity


def reference(values):
    # Compress extreme likelihoods before smoothing. Use a pooled floor so
    # nearly constant backgrounds cannot amplify tiny intensity differences.
    mean = values.mean(0)
    var = values.var(0)
    scale = np.sqrt(var + np.median(var) + 1e-6)
    return mean, scale


class SpatialDensity(PatchDensity):
    def __init__(self, base, center, spread):
        self.base = base
        self.center = center
        self.spread = spread
        self.limits = {}

    @classmethod
    def learn(cls, train, val, seed, steps=1600):
        base = PatchDensity.learn(train, val, seed, steps=steps)
        sample = np.linspace(0, len(train) - 1, min(len(train), 96), dtype=int)
        raw = np.stack([base.fields(train[i])[0] for i in sample])
        model = cls(base, *reference(np.arcsinh(raw)))
        peaks = np.array([[f.max() for f in model.fields(im)] for im in val])
        model.limits["high"] = peaks.max(0).tolist()
        model.limits["typical"] = np.median(peaks, 0).tolist()
        return model

    def fields(self, image):
        raw = self.base.fields(image)[0]
        score = (np.arcsinh(raw) - self.center) / self.spread
        return [cv.blur(score, (w, w)) for w in (1, 3, 7)]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = SpatialDensity.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    report = evaluate_detector(root, model)
    report["raw_limits"] = model.base.limits
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
