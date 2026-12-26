"""Align a spare candidate before rejecting partially visible repeated parts."""

import cv2 as cv
import numpy as np

from .patch_break import align, fit, patches
from .patch_search import PatchSearch


def measurements(tiles):
    result = []
    for im in tiles:
        z = im.astype("f")
        smooth = cv.blur(z, (5, 5))
        edge = cv.blur(abs(z - smooth), (7, 7))
        result.append(np.stack([smooth, edge]))
    return np.stack(result)


class SpareMotif:
    @classmethod
    def learn(cls, train, val):
        self = cls()
        self.search = PatchSearch.learn(train)
        if self.search is None:
            return None
        rows = [self.search.locate(im) for im in train]
        self.template, tiles = fit(patches(train, rows))
        self.low = np.quantile(measurements(tiles), 0.05, axis=0).astype("f")
        self.limits = {}
        for im in val:
            for n, (value, _) in self.responses(im).items():
                self.limits[n] = max(self.limits.get(n, 0), value)
        return self

    def responses(self, im):
        points = self.search.locate(im)
        raw = patches([im], [points], spare=False)
        tiles, delta = align(raw, self.template)
        matches = np.array(
            [
                cv.matchTemplate(x, self.template, cv.TM_CCOEFF_NORMED)[0, 0]
                for x in tiles
            ]
        )
        z = measurements(tiles)
        scores = np.maximum(self.low - z, 0) / (self.low + 1)
        out = {}
        for mode, fields in (
            ("dark", scores[:, 0]),
            ("flat", scores[:, 1]),
            ("both", np.minimum(scores[:, 0], scores[:, 1])),
        ):
            for spare in (False, True):
                candidates = matches if spare else matches[:-1]
                idx = candidates.argsort()[::-1][: self.search.count]
                for power in (1, 3):
                    values = (
                        fields[idx].sum((1, 2))
                        * np.maximum(0, candidates[idx]) ** power
                    )
                    i = values.argmax()
                    j = idx[i]
                    x, y = delta[j] + points[j, :2]
                    mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
                    local = fields[j] > 0
                    mask = cv.warpAffine(np.uint8(local), mat, im.shape[1::-1]) > 0
                    out[f"{mode}_{int(spare)}_{power}"] = (float(values[i]), mask)
        return out
