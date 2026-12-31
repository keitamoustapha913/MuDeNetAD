"""Find exposed material, inventory residue and unusual colors on one photograph."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import mobile_surround as surround
from . import tint_contrast as tint
from . import variant_visibility
from .live_grid import restore
from .live_mobile import gray
from .mobile_counts import gray_image


def visibility(train, valid, variant):
    if variant is None:
        return None
    _, ids, turns, layout, _ = variant

    def upright(im):
        view = np.rot90(im, turns)
        scale = 320 / view.shape[0]
        return cv.resize(view, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    fitted = variant_visibility.fit(
        np.stack([upright(im) for im in train]),
        np.stack([upright(im) for im in valid]),
        ids,
        layout,
    )
    if fitted is None:
        return None

    def predict(im):
        result = fitted[0](upright(im))
        if result is not None:
            return restore(np.rot90(result[-1], -turns), im.shape[:2])
        return None

    return predict


def residue(train, valid, seed):
    geometry = surround.geometry(train, gray_image, gray)
    if geometry is None:
        return None
    level, lengths, _, margin, _, locate, templates, nets = surround.train_inventory(
        geometry, (seed,)
    )

    def propose(im):
        raw = gray(im)
        peaks = locate(gray_image(im))
        parts = surround.match(raw, templates, level, peaks, margin, lengths)
        prob = surround.debris.detailprob(nets[seed], surround.color(raw))
        return surround.propose(raw, peaks, parts, prob, lengths, margin)

    limit = max(propose(im)[0] for im in valid)

    def predict(im, prior):
        area, mask = propose(im)
        if area > 1.05 * limit and prior.sum() < 2 * area:
            return mask
        return prior

    return predict


def colors(train, valid, seed):
    hist = np.zeros(64**3, np.int64)
    for im in train:
        hist += np.bincount(tint.bins(im).ravel(), minlength=len(hist))
    rare = np.maximum(0, 5 - np.log1p(hist)).astype("f") / 5
    table = np.clip(tint.palette(hist, seed), 0, 6) / 6

    def options(im):
        idx = tint.bins(im)
        return tint.options(cv.blur(rare[idx], (11, 11)), cv.blur(table[idx], (9, 9)))

    limits = np.max([[score for score, _ in options(im)] for im in valid], axis=0)

    def predict(im, prior):
        (base, region), (direct, _), (_, grown) = options(im)
        if base > limits[0] and (
            base > 0.30 * region.sum() or direct > 1.1 * max(limits[1], 1.0)
        ):
            return grown
        return prior

    return predict


@dataclass
class Surface:
    visible: object
    residual: object
    color: object

    @classmethod
    def fit(cls, train, valid, seed, variant):
        return cls(
            visibility(train, valid, variant),
            residue(train, valid, seed),
            colors(train, valid, seed),
        )

    def predict(self, im, prior):
        if self.visible is not None and (mask := self.visible(im)) is not None:
            prior = mask
        if self.residual is not None:
            prior = self.residual(im, prior)
        return prior if prior.any() else self.color(im, prior)
