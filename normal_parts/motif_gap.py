"""Look for a continuous gap within an aligned, recurring normal motif."""

import cv2 as cv
import numpy as np

from .patch_break import align, patches
from .spare_motif import SpareMotif, measurements


def connected(field):
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    sums = np.bincount(labels.ravel(), weights=field.ravel())
    sums[0] = 0
    j = sums.argmax()
    return float(sums[j]), (labels == j) & (j != 0)


class MotifGap:
    @classmethod
    def learn(cls, train, val):
        self = cls()
        self.reference = SpareMotif.learn(train, val)
        if self.reference is None:
            return None
        self.limits = {}
        for group, images in (("train", train), ("val", val)):
            for im in images:
                for name, (mass, _) in self.responses(im).items():
                    limits = self.limits.setdefault(group, {})
                    limits[name] = max(mass, limits.get(name, 0))
        return self

    def responses(self, im):
        ref = self.reference
        points = ref.search.locate(im)
        raw = patches([im], [points], spare=False)
        tiles, delta = align(raw, ref.template)
        matches = np.array(
            [
                cv.matchTemplate(x, ref.template, cv.TM_CCOEFF_NORMED)[0, 0]
                for x in tiles
            ]
        )
        idx = matches.argsort()[::-1][: ref.search.count]
        scores = np.maximum(ref.low - measurements(tiles), 0) / (ref.low + 1)
        out = {}
        for name, fields in (
            ("dark", scores[:, 0]),
            ("flat", scores[:, 1]),
            ("both", np.minimum(scores[:, 0], scores[:, 1])),
        ):
            masses, masks = zip(*(connected(field) for field in fields), strict=True)
            for power in (1, 3):
                values = np.array(masses)[idx] * np.maximum(0, matches[idx]) ** power
                i = values.argmax()
                j = idx[i]
                x, y = delta[j] + points[j, :2]
                mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
                mask = cv.warpAffine(np.uint8(masks[j]), mat, im.shape[1::-1]) > 0
                out[f"{name}_{power}"] = (float(values[i]), mask)
        return out


def select(prior, limits, responses):
    if prior.any():
        return prior
    for name in ("dark_1", "flat_1"):
        score, mask = responses[name]
        if score > max(limits["train"][name], limits["val"][name]):
            return mask
    return prior


class GapReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .turn_support import TurnInspector

        prior = TurnInspector.learn(train, val, seed)
        return cls(
            prior, MotifGap.learn(train, val) if prior.route == "mobile" else None
        )

    def complete(self, image, prior):
        if prior.any() or self.model is None:
            return prior
        return select(prior, self.model.limits, self.model.responses(image))

    def predict(self, image):
        return self.complete(image, self.prior.predict(image))
