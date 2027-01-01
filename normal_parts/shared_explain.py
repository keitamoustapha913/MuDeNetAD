"""Subtract the strongest rotated match to a recurring normal silhouette."""

import cv2 as cv
import numpy as np

from .grid_instances import align
from .shared_insert import SIDE, tiles


def template(data):
    small = np.stack([cv.resize(v, (56, 56)) for v in data])
    bank = [align(v) for v in small if (np.ptp(v, 2) > 65).sum() > 10]
    if not bank:
        return None
    med = np.median(bank, axis=0).astype("B")
    result = []
    for deg in range(0, 360, 10):
        rot = cv.getRotationMatrix2D((28, 28), deg, SIDE / 56)
        im = cv.warpAffine(med, rot, (57, 57), borderValue=(30, 30, 30))
        body = np.ptp(im, 2).astype("f")
        result.append(body[10:47, 10:47])
    return np.stack(result)


def subtract(crop, bank):
    v = np.ptp(crop, 2).astype("f")
    pad = cv.copyMakeBorder(np.float32(v > 65), 18, 18, 18, 18, cv.BORDER_CONSTANT)
    score = -1
    for t in bank:
        kernel = np.float32(t > 65)
        field = cv.matchTemplate(pad, kernel, cv.TM_CCORR_NORMED)
        _, s, _, (x, y) = cv.minMaxLoc(field)
        if s > score:
            score = s
            win = t
            corner = x, y
    x, y = corner
    mask = np.zeros_like(pad)
    mask[y : y + 37, x : x + 37] = win
    remain = (v > 65) & (cv.dilate(mask, np.ones((3, 3), "B"))[18:-18, 18:-18] < 50)
    return remain, score


class Explain:
    def __init__(self, train, valid, axes):
        self.axes = axes
        self.bank = template(np.concatenate([tiles(im, axes)[0] for im in train[:40]]))

        if self.bank is not None:
            self.limit = max(self.rank(im)[0] for im in valid)

    def rank(self, im):
        batch, regions = tiles(im, self.axes)
        k = np.argmax((np.ptp(batch, 3) > 65).sum((1, 2)))
        mask, fit = subtract(batch[k], self.bank)
        return mask.sum(), mask, regions[k], fit

    def options(self, im):
        if self.bank is None:
            return
        n, m, r, fit = self.rank(im)
        if n <= self.limit:
            return
        src = im[r]
        raw = cv.resize(m.astype("f"), src.shape[1::-1]) > 0.35
        fg = np.ptp(src, 2) > 60
        raw = cv.dilate(raw.astype("B"), np.ones((3, 3), "B")).astype(bool) & fg
        _, labels, stats, _ = cv.connectedComponentsWithStats(raw.astype("B"))
        if len(stats) < 2:
            return
        piece = labels == 1 + stats[1:, 4].argmax()
        close = cv.morphologyEx(piece.astype("B"), cv.MORPH_CLOSE, np.ones((7, 7), "B"))
        hull = cv.fillConvexPoly(
            np.zeros_like(close), cv.convexHull(cv.findNonZero(close)), 1
        )
        for key, v in zip(("raw", "piece", "close", "hull"), (raw, piece, close, hull)):
            mask = np.zeros(im.shape[:2], bool)
            mask[r] = v
            yield key, (round(fit, 4), mask)


def choose(prior, options):
    hull = options.get("hull", (0, 0))[1]
    piece = options.get("piece", (0, 0))[1]
    if hull and piece > 0.8 * hull and hull < prior < 3 * hull:
        return "hull"
    area = options.get("1_25", (0, 0))[1]
    outside = options.get("clip32", (0, 0))[0]
    if area and prior < 2 * area and outside >= 2 / 3:
        if "join18" in options and options["join18"][1] <= 1.5 * area:
            return "join18"
        return "1_25"
    return None


class InsertReview:
    def __init__(self, prior, net, shape):
        self.prior = prior
        self.net = net
        self.shape = shape

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cells import discover
        from .shared_insert import Intruder
        from .shared_site_tip import TipReview

        prior = TipReview.learn(train, valid, seed)
        axes = discover(train)
        if axes is None:
            return cls(prior, None, None)
        return cls(
            prior,
            Intruder(train, valid, axes, seed, matched=False),
            Explain(train, valid, axes),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.net is None:
            return prior
        options = dict(self.net.options(image))
        options.update(self.shape.options(image))
        key = choose(
            prior.sum(), {k: (score, m.sum()) for k, (score, m) in options.items()}
        )
        return prior if key is None else options[key][1]
