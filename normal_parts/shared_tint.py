"""Grow broad discoloration warnings from unusually strong local color differences."""

import cv2 as cv
import numpy as np

from .peak_set import discover


def channels(image, width):
    b, g, r = cv.split(cv.blur(image.astype("f"), (width, width)))
    return (r - b, r - g, g - b, g - r, b - g, b - r)


def component(field, point, threshold):
    _, labels = cv.connectedComponents((field > threshold).astype("B"))
    return labels == labels[point]


class Tint:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        pop = discover(train[::8])
        if not pop.count or pop.separation <= 1:
            return None
        self = cls()
        self.width = 2 * pop.radius + 1
        self.limit = np.ones(6)
        for images in (train, valid):
            for im in images:
                self.limit = np.maximum(
                    self.limit, [z.max() for z in channels(im, self.width)]
                )
        return self

    def options(self, image):
        fields = channels(image, self.width)
        peaks = np.array([z.max() for z in fields]) / self.limit
        j = peaks.argmax()
        if peaks[j] <= 1:
            return
        field = fields[j]
        pt = np.unravel_index(field.argmax(), field.shape)
        core = component(field, pt, self.limit[j])
        broad = component(field, pt, self.limit[j] / 2)
        yield "core", (float(self.width**2), core)
        yield "broad", (float(peaks[j]), broad)


def select(prior, options, method="selected"):
    if not prior or "core" not in options:
        return None
    unit, core = options["core"]
    _, size = options["broad"]
    if method == "all":
        return "broad"
    if min(prior, core) > 3 * unit and prior < size < 2 * prior:
        return "core" if method == "core" else "broad"
    return None


class TintReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_ripple import RippleReview

        prior = RippleReview.learn(train, valid, seed)
        return cls(
            prior,
            Tint.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        mask = options[key][1]
        return mask if (mask & prior).sum() > prior.sum() / 2 else prior
