"""Transfer the outline of a normal item to a new color using partial observations."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .grid_fragment import normal_grid
from .grid_material import bins
from .live_grid import shrink
from .shared_cell_detail import crops
from .shared_cells import discover


def match(crop, rare, model):
    b, _, r = crop.astype("f").transpose(2, 0, 1)
    bright = np.minimum((r - b - 9) / 20, (r - 42) / 35).clip(0, 1)
    best = -1
    src = cv.copyMakeBorder(rare.astype("f"), 48, 48, 48, 48, cv.BORDER_CONSTANT)
    light = cv.copyMakeBorder(bright, 48, 48, 48, 48, cv.BORDER_CONSTANT)
    for side, _, _, _, _, M in model[2]:
        if side:
            continue
        body, tip = [cv.warpAffine(v.astype("f"), M * 2, (97, 97)) for v in model[:2]]
        overlap = cv.matchTemplate(src, body, cv.TM_CCORR)
        evidence = cv.matchTemplate(light, tip, cv.TM_CCORR) / max(tip.sum(), 1)
        fit = 2 * overlap / (body.sum() + rare.sum())
        _, score, _, (x, y) = cv.minMaxLoc(fit + 0.25 * evidence)
        if score > best:
            best = score
            T = 2 * M.copy()
            T[:, 2] += [x - 48, y - 48]
            quality = float(fit[y, x])
            signal = float(evidence[y, x])
            win = T
    return (
        quality,
        signal,
        [cv.warpAffine(v.astype("f"), win, crop.shape[1::-1]) for v in model[:2]],
    )


class Recolor:
    @classmethod
    def learn(
        cls,
        train,
        valid,
    ):
        axes = discover(train)
        if axes is None:
            return None
        grid = normal_grid(np.stack([shrink(i) for i in train]))
        if grid is None:
            return None
        obj = cls()
        obj.axes = axes
        obj.model = grid[2]
        counts = np.zeros(64**3, np.int64)
        for im in train:
            for region in crops(im, axes):
                np.add.at(counts, bins(im[region]), 1)
        obj.distances = (
            distance_transform_edt(counts.reshape(64, 64, 64) < 3).astype("f").ravel()
            * 4
        )
        obj.limit = max(obj.peak(im)[0] for im in valid)
        return obj

    def peak(self, im):
        f = self.distances[bins(im)]
        mean = cv.blur(f, (5, 5))
        s, r = max(
            ((float(mean[r].max()), r) for r in crops(im, self.axes)),
            key=lambda a: a[0],
        )
        return s, r, f[r]

    def options(self, im):
        s, r, f = self.peak(im)
        if s <= self.limit:
            return
        rare = f > self.limit * 0.5
        if rare.sum() < 0.3 * self.model[0].sum() * 4:
            return
        r = tuple(slice(k.start - 6, k.stop + 6) for k in r)
        rare = np.pad(rare, 6)
        f = np.pad(f, 6)
        quality, signal, (body, tip) = match(im[r], rare, self.model)
        b, _, red = im[r].astype("f").transpose(2, 0, 1)
        near = cv.dilate(tip, np.ones((5, 5), "B")) > 0.15
        visible = near & (red - b > 10) & (red > 50)
        guided = rare | visible
        strong = f > 0.55 * s
        core = cv.dilate(strong.astype("B"), np.ones((5, 5), "B")).astype(bool) & rare
        thick = cv.dilate(visible.astype("B"), np.ones((3, 3), "B")).astype(bool)
        for key, value, m in [
            ("core", s, core),
            ("thick", signal, rare | thick),
            ("blend", signal, rare | visible | (tip > 0.45)),
            ("guided", signal, guided),
            ("compact", s, strong),
            ("body", quality, rare),
            ("union", signal, rare | (tip > 0.25)),
            ("full", signal, (body + tip) > 0.25),
            ("both", signal, rare | ((body + tip) > 0.25)),
        ]:
            mask = np.zeros(im.shape[:2], bool)
            mask[r] = m
            yield key, (value, mask)


def choose(prior, options, method="thick"):
    quality, area = options.get("body", (0, 0))
    if not area or prior < area * 0.75 or prior > area * 2:
        return None
    if quality > 0.8 and prior < 1.5 * area:
        return method
    if quality < 0.4 and options["compact"][1] < area / 2:
        return "core"
    return None


class RecolorReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_trace import TraceReview

        return cls(TraceReview.learn(train, valid, seed), Recolor.learn(train, valid))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        opts = dict(self.model.options(image))
        key = choose(prior.sum(), {k: (v, m.sum()) for k, (v, m) in opts.items()})
        return prior if key is None else opts[key][1]
