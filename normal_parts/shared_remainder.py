"""Look for excess colored material outside the learned landmark inventory."""

import cv2 as cv
import numpy as np

from .materials import coverage_level, saturation
from .shared_overhang import Overhang


class Remainder:
    @classmethod
    def learn(cls, train, valid, seed, base=None):
        obj = base or Overhang.learn(train, valid, seed)
        if obj is None:
            return None
        self = cls()
        self.c = obj.crowd
        self.level = coverage_level(train)[0]
        self.limit = np.max([[m.sum() for m in self.regions(im)] for im in valid], 0)
        return self

    def regions(self, im):
        pts = np.column_stack(self.c.detector.locate(im))
        m = np.uint8(self.c.part & (saturation(im) > self.level))
        for factor in (1, 1.15, 1.3, 1.45, 1.6):
            if pts[-1, 2] > self.c.limit or pts[-2, 2] <= self.c.limit:
                yield np.zeros_like(m, bool)
                yield np.zeros_like(m, bool)
                continue
            field = m.copy()
            for xy in pts[:-1, :2]:
                cv.circle(
                    field,
                    tuple(np.rint(xy).astype(int)),
                    round(self.c.radius * factor),
                    0,
                    -1,
                )
            _, cc, stats, _ = cv.connectedComponentsWithStats(field)
            yield cc == np.argmax(stats[1:, 4]) + 1 if len(stats) > 1 else field > 0
            d = max(1, round(self.c.radius * 0.15))
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            opened = cv.morphologyEx(field, cv.MORPH_OPEN, kernel)
            _, cc, stats, _ = cv.connectedComponentsWithStats(opened)
            yield cc == np.argmax(stats[1:, 4]) + 1 if len(stats) > 1 else field > 0

    def options(self, im):
        for i, m in enumerate(self.regions(im)):
            if m.sum() > self.limit[i]:
                yield str(i), (float(m.sum() / max(1, self.limit[i])), m)


def select(prior, options, method="opened"):
    if not {"0", "7", "9"} <= options.keys():
        return None
    if options["7"][1] <= options["9"][1]:
        return None
    if prior > 2 * options["7"][1] and options["9"][0] <= 1.5:
        return None
    key = "5" if "5" in options else "7"
    if method == "raw":
        return str(int(key) - 1) if str(int(key) - 1) in options else None
    return key


class RemainderReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_overhang import OverhangReview

        prior = OverhangReview.learn(train, valid, seed)
        if prior.model is None:
            return cls(prior, None)
        return cls(prior, Remainder.learn(train, valid, seed, base=prior.model))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
