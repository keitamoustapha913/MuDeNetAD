"""Find exposed background in a normally continuous foreground."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_boundary import MobileBoundary
from .outline_completion import OutlineCompletion, border, gray


def stability(train):
    sample = [gray(im) for im in train[::10]]
    threshold = np.quantile(np.concatenate([border(im) for im in sample]), 0.997)
    freq = np.mean(np.stack(sample) > threshold, axis=0)
    coverage = float(freq.mean())
    stable = float((freq > 0.9).mean() / coverage) if coverage else 0.0
    return coverage, stable


def eligible(coverage, stable):
    return 0.1 < coverage < 0.95 and stable > 0.9


@dataclass
class StableOutline:
    outline: OutlineCompletion
    boundary: MobileBoundary

    @classmethod
    def learn(cls, train, val, seed):
        if not len(train) or not len(val) or not eligible(*stability(train)):
            return None
        outline = OutlineCompletion.learn(train, val, seed)
        if outline is None:
            return None
        with torch.random.fork_rng(devices=[]):
            boundary = MobileBoundary.learn(train, seed)
        if boundary is None:
            return None
        return cls(outline, boundary).calibrate(train, val)

    def calibrate(self, train, val):
        # Edge variability differs around the same outline. Store the strongest
        # reconstruction error observed near each pixel of a normal photograph.
        local = np.zeros(train.shape[1:3], "f")
        for group in (train, val):
            for im in group:
                labels, scores = self.outline.fields(im)["learned"]
                np.maximum(local, scores[labels], out=local)
        self.global_limit = max(
            self.outline.limits["learned", s] for s in ("train", "validation")
        )
        self.local = neighborhood(local, self.global_limit)
        self.core = interior(self.outline.prior, local.shape)
        return self

    def options(self, im):
        fields = self.outline.fields(im)
        fixed, values = fields["fixed"]
        limit = max(self.outline.limits["fixed", s] for s in ("train", "validation"))
        opts = {}
        if values.max() > limit:
            opts["fixed"] = values[fixed] > limit
        labels, scores = fields["learned"]
        if scores.max() > self.global_limit:
            opts["global"] = scores[labels] > self.global_limit
        mask = local_gaps(labels, scores, self.local)
        if not mask.any():
            small = interior_gaps(labels, scores, self.core)
            if small.any():
                opts["small"] = small
        if mask.any():
            opts["local"] = mask
            # One reduced-resolution cell gives room to include a rough rim.
            wide = cv.dilate(np.uint8(mask), np.ones((9, 9), "B")) > 0
            opts["wide"] = wide
            opts["rough"] = self.boundary.refine(im, wide)
        return opts

    def predict(self, im, prior):
        opts = self.options(im)
        sizes = {k: int(m.sum()) for k, m in opts.items()}
        return opts.get(choose(sizes, int(prior.sum())), prior)


def interior(prior, shape):
    stable = cv.resize(prior, shape[::-1]) > 0.999
    return cv.erode(np.uint8(stable), np.ones((15, 15), "B")) > 0


def interior_gaps(labels, scores, core):
    # Reject the entire component if any part touches a variable edge.
    outside = np.bincount(labels[~core], minlength=len(scores))
    return ((outside == 0) & (scores > 1))[labels]


def neighborhood(local, limit):
    r = max(1, round(min(local.shape) / 10))
    return np.maximum(cv.dilate(local, np.ones((2 * r + 1,) * 2, "B")), limit * 0.1)


def local_gaps(labels, scores, limits):
    maxima = np.zeros(len(scores))
    np.maximum.at(maxima, labels.ravel(), limits.ravel())
    return (scores > maxima)[labels]


def choose(sizes, prior, mode="replace"):
    if mode == "replace" and not prior and sizes.get("small"):
        return "small"
    key = "rough" if mode == "replace" else mode
    if mode == "before" or not sizes.get(key):
        return None
    if not prior:
        return key
    # A thin sliver at the edge can be ordinary movement. Require a solid
    # core and a major disagreement in area to override an existing warning.
    if (
        mode == "replace"
        and sizes.get("global")
        and sizes["local"] * 2 >= sizes["wide"]
    ) and (prior > 3 * sizes["wide"] or prior * 3 < sizes["local"]):
        return key
    return None
