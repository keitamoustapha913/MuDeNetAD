"""Extend background intrusions along learned rough boundaries."""

import cv2 as cv
import numpy as np

from .enclosure_damage import border, depth
from .site_enclosure import frame
from .site_ragged_edge import RaggedEdge


def cores(im, cut):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    f = frame(im)
    if f is None:
        return
    d = depth(g, f)
    q = cv.blur(g, (5, 5))
    m = (q <= cut) & (d >= 6)
    _, l, st, _ = cv.connectedComponentsWithStats(m.astype("B"))
    for i in np.argsort(-st[1:, 4])[:10] + 1:
        if st[i, 4] < 60:
            break
        mask = l == i
        o, axes, size = f
        y, x = np.where(mask)
        local = (np.stack([x, y], 1) - o) @ axes.T
        corner = np.minimum(local, size - local).min(0).max() <= 10
        yield float(d[mask].max()), mask, d, corner


class Fray:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        self = cls()
        self.cut = np.median(
            [
                np.percentile(
                    border(cv.blur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (5, 5))), 99.9
                )
                for im in train
            ]
        )
        self.limit = max(
            (h for im in valid for h, _, _, _ in cores(im, self.cut)), default=6.0
        )
        self.corner = max(
            (h for im in train for h, _, _, corner in cores(im, self.cut) if corner),
            default=self.limit,
        )
        self.model = RaggedEdge.learn(train, seed)
        return self if self.model is not None else None

    def options(self, image):
        top = max(
            (
                (h / (self.corner if corner else self.limit), m, d)
                for h, m, d, corner in cores(image, self.cut)
            ),
            key=lambda a: a[0],
            default=None,
        )
        if top is None or top[0] <= 1:
            return
        h, m, d = top
        base = (
            cv.dilate(
                m.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
            )
            > 0
        ) & (d >= 0)
        yield "base", (h, base)
        for width in (16, 32, 64):
            mask = self.model.predict(image, base, width) & (d >= 0)
            yield str(width), (h, mask)


def select(prior, options, method="selected"):
    key = "64" if method == "selected" else method
    if not prior or key not in options:
        return None
    score, size = options[key]
    if prior < size < 6 * prior and score > 1.5:
        return key
    return None


class FrayReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cap import CapReview

        prior = CapReview.learn(train, valid, seed)
        return cls(
            prior,
            Fray.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        return options[key][1]
