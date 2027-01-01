"""Recover missing spans only when a predicted extension looks vacant."""

import cv2 as cv
import numpy as np

from . import extent_sets as ext
from . import length_completion as lc
from . import length_recovery as lr


def midvals(train, rows, sizes):
    val = []
    for im, r in zip(train[::3], rows, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for _, ii in lc.groups(r, sizes):
            a = []
            for i in ii:
                w, h, x, y, t, _ = map(float, r[i])
                p = cv.boxPoints(((x, y), (w * 0.6, h * 0.5), np.rad2deg(t)))
                m = cv.fillConvexPoly(np.zeros_like(gray), np.rint(p).astype("i"), 1)
                if m.any():
                    a.append(np.median(gray[m > 0]))
            if a:
                val.append(np.median(a))
    return np.array(val)


class Mate:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        images = list(train[::3])
        rows = [ext.proposals(im) for im in images]
        sizes = lc.discover_sizes(rows)
        if sizes is None:
            return None
        levels = midvals(train, rows, sizes)
        if not len(levels):
            return None
        recovery = lr.fit_normal(images, list(valid), (seed,))
        if recovery is None:
            return None
        return cls(
            seed,
            lc.fit_normal(images, list(valid), (seed,)),
            recovery,
            np.percentile(levels, 5),
        )

    def __init__(self, seed, completion, recovery, floor):
        self.seed = seed
        self.completion = completion
        self.recovery = recovery
        self.floor = floor

    def options(self, image):
        if self.completion is not None:
            observe, models, records, sizes, span = self.completion
            view, items = observe(image)
            result = lc.infer(models[self.seed], view, items, sizes, span, image)
            if result is not None:
                scores, masks = result
                limits = records[self.seed]["limits"]
                if scores[1] > limits[1] or scores[2] > limits[2]:
                    yield "duplicate", masks[-1]

        models, records, sizes, span, reference = self.recovery
        model, detector = models[self.seed]
        limit = records[self.seed]["limit"]
        view = lr.short.observe(image, min(sizes))
        s, z = lr.measure(view, detector, span)
        if s <= limit:
            return
        result = lr.masks(
            image, ext.proposals(image), view, z, model, sizes, span, limit, reference
        )
        if result is None:
            return
        seen, prediction, masks = result
        m = masks[-1]
        if not m.any():
            return
        yield "raw", m
        if max(prediction) < 0.5 and sum(seen) >= model[1]:
            return
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if np.median(gray[m]) >= self.floor:
            return
        yield "vacant", m
        found = lr.fragments(view, z, span, model[1], limit)[
            : max(1, model[1] - sum(seen))
        ]
        refine = lr.align(image)
        for key, stop in [("short", min(sizes)), ("long", max(sizes))]:
            yield (
                key,
                np.logical_or.reduce(
                    [
                        lr.projection(view, ids, stop, span, gray.shape, refine)
                        for ids in found
                    ]
                ),
            )


def choose(area, opts, method="vacant"):
    if method in opts and (method != "empty" or not area):
        return method
    if not area:
        if method == "empty" and "vacant" in opts:
            return "vacant"
        if "duplicate" in opts:
            return "duplicate"
    return None


class MateReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_zone import ZoneReview

        return cls(ZoneReview.learn(train, valid, seed), Mate.learn(train, valid, seed))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        opts = dict(self.model.options(image))
        return opts.get(choose(prior.sum(), opts), prior)
