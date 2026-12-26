"""Calibrate connected regions of excess neural surprise on good photographs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .spatial_density import SpatialDensity


def groups(field, threshold):
    _, labels = cv.connectedComponents(np.uint8(field > threshold))
    mass = np.bincount(labels.ravel(), weights=(field - threshold).clip(0).ravel())
    mass[0] = 0
    return labels, mass


class DensityMass:
    def __init__(self, model):
        self.model = model
        self.limits = dict(model.limits)

    @classmethod
    def learn(cls, train, val, seed):
        model = SpatialDensity.learn(train, val, seed)
        result = cls(model)
        maxima = np.zeros(3)
        for im in val:
            for i, field in enumerate(model.fields(im)):
                _, mass = groups(field, model.limits["typical"][i])
                maxima[i] = max(maxima[i], mass.max())
        result.limits["mass"] = maxima.tolist()
        return result

    def masks(self, image):
        out = {}
        for i, field in enumerate(self.model.fields(image)):
            typical = self.limits["typical"][i]
            high = self.limits["high"][i]
            labels, mass = groups(field, typical)
            hot = np.unique(labels[field > high])
            for rule, keep in (
                ("mass", mass > self.limits["mass"][i]),
                (
                    "both",
                    (mass > self.limits["mass"][i])
                    & np.isin(np.arange(len(mass)), hot),
                ),
            ):
                if not keep.any():
                    continue
                selected = keep[labels]
                for ratio in (0, 0.25, 0.5):
                    mask = selected & (field > typical + ratio * (high - typical))
                    if mask.any():
                        out[f"{(1, 3, 7)[i]}_{rule}_{ratio}"] = (
                            cv.resize(mask.astype("f"), image.shape[1::-1]) > 0.5
                        )
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = DensityMass.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
