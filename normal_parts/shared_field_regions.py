"""Calibrate region scores against the normal variation at their own locations."""

import cv2 as cv
import numpy as np


def scale(reference, floor):
    # A bright edge can move slightly between shots.
    return np.maximum(cv.blur(reference, (3, 3)), floor)


def normalize(valid):
    """Use a held-out maximum for each validation example, avoiding self-comparison."""
    if len(valid) < 3:
        raise ValueError("Need at least three normal reference maps")
    floor = np.percentile(valid, 75).clip(min=1e-6)
    top = np.partition(valid, -2, axis=0)[-2:]
    reference = scale(top[-1], floor)
    held = np.stack(
        [m / scale(np.where(m == top[-1], top[-2], top[-1]), floor) for m in valid]
    )
    return reference, held


def regions(weights):
    hot = cv.morphologyEx(
        (weights > 0).astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B")
    )
    n, labels = cv.connectedComponents(hot)
    mass = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=n)
    area = np.bincount(labels.ravel(), minlength=n)
    return labels, {"sum": mass, "balanced": mass / np.sqrt(area.clip(min=1))}


class Decision:
    def __init__(self, valid):
        self.reference, held = normalize(valid)
        self.cut = {}
        self.limits = {}
        for name, stack in [("raw", valid), ("relative", held)]:
            cut = np.percentile(stack, 99)
            self.cut[name] = cut
            maxima = []
            for m in stack:
                _, scores = regions((m - cut).clip(min=0))
                maxima.append([s.max() for s in scores.values()])
            for key, values in zip(scores, np.array(maxima).T, strict=True):
                self.limits[name + "_" + key] = [
                    values.max(),
                    np.percentile(values, 95),
                ]

    def candidates(self, m):
        for name, v in [("raw", m), ("relative", m / self.reference)]:
            labels, scores = regions((v - self.cut[name]).clip(min=0))
            for key, s in scores.items():
                method = name + "_" + key
                best = int(s.argmax())
                mask = (labels == best) & (best != 0)
                yield method, labels, mask, s[best], self.limits[method]


def resize(mask, shape):
    return cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def diagnose(labels, best, accepted, truth):
    if (best & truth).any():
        return "hit" if accepted else "rejected"
    return "outranked" if (resize(labels > 0, truth.shape) & truth).any() else "absent"
