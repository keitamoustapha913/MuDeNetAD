"""Learn foreground occupied by expected parts and localize unexplained texture."""

import cv2 as cv
import numpy as np
import torch

from .mobile_extent import MobileExtent, locate
from .mobile_texture import features, strongest, train_texture
from .motif_damage import locate as find_parts
from .motif_space import bounds
from .moving_surplus import Surplus
from .paired_extent import lengths
from .patch_break import fit, patches
from .patch_search import PatchSearch, symmetric
from .texture_residual import hull, support


def fit_templates(detector, length, images):
    views = np.stack([length.observe(im, locate(detector, im))[0] for im in images])
    modes = abs(
        lengths(length.model.net, views)[..., None] - length.model.expected
    ).argmin(-1)
    length.surplus = Surplus.learn(views, modes, 0)
    return length.surplus is not None


def motif_template(train, search):
    rows = np.stack([search.locate(im) for im in train])
    template, _ = fit(patches(train, rows))
    return symmetric(np.float32(template)).astype("uint8"), rows


class MobileResidue:
    @classmethod
    def fit(cls, train, detector, length, seed):
        search = PatchSearch.learn(train)
        if search is None or not fit_templates(detector, length, train):
            return None
        self = cls()
        self.template, rows = motif_template(train, search)
        self.count = search.count
        self.detector = detector
        self.length = length
        self.radius = round(length.radius)
        points = rows[:, :-1, :2].reshape(-1, 2)
        avg = np.mean([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train], 0)
        x0, x1 = bounds(avg.mean(0), points[:, 0])
        y0, y1 = bounds(avg.mean(1), points[:, 1])
        self.region = np.zeros(avg.shape, bool)
        r = self.radius
        self.region[y0 + r : y1 - r, x0 + r : x1 - r] = True
        if not self.region.any():
            return None
        data = np.stack(
            [np.dstack([features(im)[0], self.long_mask(im)]) for im in train]
        )
        with torch.random.fork_rng(devices=[]):
            self.net = train_texture(data, seed)
        return self

    def long_mask(self, im):
        return support(im, locate(self.detector, im), self.length, local=True)

    def compact(self, im):
        mask = np.zeros(im.shape[:2], "B")
        for x, y, _ in find_parts(im, self.template, self.count)[:-1]:
            cv.circle(mask, (round(x), round(y)), len(self.template) // 2, 1, -1)
        return mask > 0

    @torch.no_grad()
    def fields(self, im):
        inputs, grad = features(im)
        score = self.net.raw(inputs)
        neural = cv.resize(score, im.shape[1::-1]) > 0
        return grad, neural, self.long_mask(im), self.compact(im)

    @classmethod
    def learn(cls, train, val, seed):
        base = MobileExtent.learn(train, val, seed)
        if base is None:
            return None
        self = cls.fit(train, base.detector, base.length, seed)
        if self is not None:
            self.calibrate(val)
        return self

    def calibrate(self, val):
        self.limits = {}
        for im in val:
            for k, (score, _) in self.responses(im).items():
                self.limits[k] = max(self.limits.get(k, 0), score)

    def responses(self, im):
        grad, neural, long, compact = self.fields(im)
        return proposals(self.region, grad, neural, long, compact)

    def options(self, im):
        return {
            k: mask
            for k, (score, mask) in self.responses(im).items()
            if score > self.limits[k]
        }

    def predict(self, im, prior):
        opts = self.options(im)
        return opts.get(
            choose({k: int(m.sum()) for k, m in opts.items()}, int(prior.sum())), prior
        )


def grow(mask, w):
    return cv.dilate(np.uint8(mask), np.ones((w, w), "B")) > 0


def proposals(region, grad, neural, long, compact):
    out = {}
    for name, active, w in [
        ("net", neural, 7),
        ("local", long, 13),
        ("union", neural | long, 9),
    ]:
        valid = region & ~grow(active | compact, w)
        score, mask = strongest(valid & (grad > 12))
        out[name] = (score, hull(mask))
        if name == "net":
            core = mask & (grad > 20)
            out["core"] = (score, hull(core if core.any() else mask))
            closed = cv.morphologyEx(
                np.uint8(mask), cv.MORPH_CLOSE, np.ones((13, 13), "B")
            )
            out["closed"] = (score, grow(closed, 3))
    # A model that sees the same texture on an extra part can mistakenly explain it.
    # Check disconnected network regions outside the expected projections.
    residual = region & ~grow(long | compact, 13)
    score, mask = strongest(neural & residual)
    out["detached"] = (score, hull(mask))
    score, mask = strongest(
        (grad > 7) & residual & (cv.blur(np.float32(grad > 7), (15, 15)) > 0.2)
    )
    out["dense"] = (score, hull(mask))
    return out


def choose(sizes, prior, mode="full"):
    """Fill empty predictions only, preserving existing inventory alarms."""
    if prior or mode == "before":
        return None
    key = "net" if mode == "full" else mode
    return key if sizes.get(key, 0) > 0 else None
