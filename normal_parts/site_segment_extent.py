"""Calibrate peak and broad alarms from clean maps without anomaly masks."""

import numpy as np


def strength(x, fraction):
    flat = x.reshape(*x.shape[:-2], -1)
    k = max(1, round(fraction * flat.shape[-1]))
    return np.partition(flat, -k, axis=-1)[..., -k:].mean(-1)


class Extent:
    def __init__(self, clean, *, standardize=False):
        self.center = clean.mean(0) if standardize else 0
        self.scale = (
            np.maximum(clean.std(0), 0.5 * clean.std((0, 2, 3))[:, None, None]).clip(
                1e-5
            )
            if standardize
            else 1
        )
        z = self.normalize(clean)
        self.center_score, self.spread = self.reference(z)
        self.gate = np.quantile(self.score(z), 0.95, axis=0)
        self.cut = np.quantile(z, 0.995, axis=(0, 2, 3))

    def normalize(self, x):
        return (x - self.center) / self.scale

    def summary(self, x):
        return np.stack([strength(x, f) for f in (0, 0.05, 0.25, 1)], -1)

    def reference(self, x):
        a = self.summary(x)
        return a.mean(0), a.std(0).clip(1e-5)

    def score(self, x):
        return ((self.summary(x) - self.center_score) / self.spread).max(-1)

    def apply(self, x):
        z = self.normalize(x)
        active = self.score(z) > self.gate
        return z, (np.where(active, -np.inf, np.inf), self.cut)
