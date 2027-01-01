"""Recognize a landmark extending into a normally empty boundary."""

import cv2 as cv
import numpy as np

from .site_crowd import Crowd
from .site_material_range import Extension, intrusion


class Overhang:
    @classmethod
    def learn(cls, train, valid, seed):
        self = cls()
        self.crowd = Crowd.learn(train, valid, seed)
        if self.crowd is None:
            return None
        self.extension = Extension.learn(self, train, valid)
        return self

    def options(self, im):
        c = self.crowd
        e = self.extension
        points = np.column_stack(c.detector.locate(im))
        if not points[-2, 2] > c.limit >= points[-1, 2]:
            return
        i, d = intrusion(im, points, e.stable, e.cut, c.radius)
        if len(d) <= e.limit:
            return
        center = tuple(np.rint(points[i, :2]).astype(int))
        for percentile in (50, 75, 95):
            radius = round(np.percentile(d, percentile))
            if radius <= c.radius:
                continue
            mask = cv.circle(np.zeros(im.shape[:2], "B"), center, radius, 1, -1) > 0
            yield str(percentile), (len(d) / max(1, e.limit), mask)


def select(prior, options, method="95"):
    if prior and method in options:
        return method
    return None


class OverhangReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_dimming import DimmingReview

        prior = DimmingReview.learn(train, valid, seed)
        return cls(
            prior,
            Overhang.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
