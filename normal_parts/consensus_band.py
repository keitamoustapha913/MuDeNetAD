"""Complete partial consensus warnings using openings larger than recurring examples."""

import cv2 as cv
import numpy as np

from .large_opening import candidates, region
from .opening_scan import discover
from .radial_profile import confidence, learn, measure


def extend(prior, bands):
    best = 1 / 3
    result = prior
    for band in bands:
        shared = np.count_nonzero(prior & band)
        if 2 * shared <= np.count_nonzero(prior):
            continue
        overlap = shared / np.count_nonzero(prior | band)
        if overlap > best:
            best = overlap
            result = prior | band
    return result


class Completion:
    def __init__(self, net, radius):
        self.net = net
        self.radius = radius

    @classmethod
    def learn(cls, train, seed):
        samples = discover(train)
        if not samples:
            return None
        radius = np.sqrt(max(a for _, _, a, _, _ in samples) / np.pi)
        return cls(learn(train, seed), radius)

    def bands(self, image, warning):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for center, radius, _ in candidates(image):
            if radius <= self.radius:
                continue
            x, y = center
            d = 5 * radius + 2
            if not warning[
                max(0, int(y - d)) : int(y + d), max(0, int(x - d)) : int(x + d)
            ].any():
                continue
            v = measure(gray, center, radius)
            if confidence(self.net, v) > 0.5:
                yield region(gray, center, radius, v)

    def predict(self, image, warning):
        return extend(warning, self.bands(image, warning)) if warning.any() else warning


class CompletedInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .split_inspector import SplitInspector

        prior = SplitInspector.learn(train, val, seed)
        return cls(
            prior, Completion.learn(train, seed) if prior.route == "mobile" else None
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        return self.model.predict(image, prior) if self.model is not None else prior
