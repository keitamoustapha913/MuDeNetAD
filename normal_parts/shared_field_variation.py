"""Estimate local score variability from healthy images without using a fixed region mask."""

import numpy as np

from .shared_field_regions import regions


def profile(total, square, count):
    mean = total / count
    # Shrink unstable scales toward the typical variance in this collection.
    variance = np.maximum(0, square / count - mean**2)
    return mean, np.sqrt(variance + 0.1 * variance.mean() + 1e-6)


def variation(valid):
    if len(valid) < 3:
        raise ValueError("Need at least three normal reference maps")
    logged = np.log1p(valid.astype("d"))
    total = logged.sum(0)
    square = (logged**2).sum(0)
    n = len(valid)
    samples = []
    for m in logged:
        mean, scale = profile(total - m, square - m * m, n - 1)
        samples.append((m - mean) / scale)
    return profile(total, square, n), np.stack(samples)


def strongest(score, cut):
    labels, values = regions((score - cut).clip(min=0))
    mass = values["sum"]
    best = int(mass.argmax())
    return mass[best], (labels == best) & (best != 0)


class Variation:
    def __init__(self, valid):
        (self.center, self.scale), held = variation(valid)
        self.rules = {}
        for name, stack in [("high", held), ("two_sided", abs(held))]:
            cut = np.percentile(stack, 99)
            limit = max(strongest(x, cut)[0] for x in stack)
            self.rules[name] = cut, limit

    def detect(self, m):
        score = (np.log1p(m.astype("d")) - self.center) / self.scale
        for name, x in [("high", score), ("two_sided", abs(score))]:
            cut, limit = self.rules[name]
            value, mask = strongest(x, cut)
            yield name, mask & (value > limit)
