"""Estimate local reliability from held-out normal photographs."""

import cv2 as cv
import numpy as np
import torch

from fine_context import tiles
from normal_parts.data import read
from tile_expectation import colors, select


def score(x, mean, scale):
    raw = (abs(x - mean) / scale.clip(0.006)).sum(-1)
    return cv.GaussianBlur(raw, (3, 3), 0.8)


def leave_one_out(x):
    n = len(x)
    if n < 3:
        raise ValueError("Need at least three examples")
    total = x.sum(0, dtype=np.float64)
    squares = np.square(x, dtype=np.float64).sum(0)
    for row in x:
        mean = (total - row) / (n - 1)
        variance = (squares - np.square(row, dtype=np.float64)) / (n - 1) - mean**2
        yield score(row, mean, np.sqrt(variance.clip(0))).astype("f")


def nearby(field):
    return cv.dilate(field, np.ones((5, 5), "uint8"))


def calibrate(training, valid):
    # All training fields exclude the image under evaluation from their normal statistics.
    normal = np.concatenate([training, valid])
    first = np.zeros_like(normal[0])
    second = first.copy()
    for field in normal:
        value = nearby(field)
        second = np.maximum(second, np.minimum(value, first))
        first = np.maximum(first, value)
    grow = float(np.quantile(valid, 0.995))
    limit = max(
        float((field / (grow + np.where(nearby(field) == first, second, first))).max())
        for field in normal
    )
    return grow, float(valid.max()), float(normal.max()), limit, first


def load(paths):
    return colors(np.stack([tiles(read(p)) for p in paths])).numpy()


class Reliable:
    def __init__(self, root):
        x = load(sorted((root / "train/good").glob("*.png")))
        valid = load(sorted((root / "validation/good").glob("*.png")))
        scale, mean = torch.std_mean(torch.from_numpy(x), dim=0, unbiased=False)
        self.mean = mean.numpy()
        self.scale = scale.numpy()
        fields = np.stack([score(row, self.mean, self.scale) for row in valid])
        self.grow, self.valid, self.limit, self.local, self.reference = calibrate(
            np.stack(list(leave_one_out(x))), fields
        )

    def predict(self, x):
        field = score(x, self.mean, self.scale)
        adjusted = field / (self.reference + self.grow)
        out = {
            "valid": select(field, self.valid, self.grow),
            "heldout": select(field, self.limit, self.grow),
        }
        # Keep the original region around peaks passing the local reliability check.
        seed = (adjusted > self.local) & (field > self.grow)
        n, ids = cv.connectedComponents(np.uint8(field > self.grow))
        active = np.zeros(n, bool)
        active[ids[seed]] = True
        out["local"] = active[ids]
        return out, float(field.max() / self.limit), float(adjusted.max() / self.local)
