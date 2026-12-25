"""Use stationary evidence to stop a completion at a persistent boundary."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .axis_completion import intensity
from .role_mass import shift
from .stationary import gray, register
from .terminal_completion import Terminals, project


def trim(mask, background, image):
    # Confirm that a persistent surface remains visible in this view.
    visible = (background > np.median(background) + 30) & (gray(image) > 50)
    near = cv.dilate(np.uint8(visible), np.ones((3, 3), "uint8")) > 0
    candidate = mask & ~near
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(candidate))
    clean = (labels > 0) & (stats[labels, 4] >= 8)
    return clean if clean.sum() > 0.25 * mask.sum() else mask


def curvature(atlas, view):
    """Fit a quadratic to the strongest narrow ridge in a directed crop."""
    r = atlas.r
    k = round(atlas.size[0]) + 2
    strip = intensity(view)[
        r - k : r + k + 1, 2 * r + atlas.start + 3 : 2 * r + atlas.end - 3
    ]
    if (
        strip.shape[1] < 5
        or np.percentile(strip.max(0) - np.median(strip, axis=0), 10) < 45
    ):
        return 0.0
    weights = (strip - 0.7 * strip.max(0)).clip(0, 120)
    weights *= abs(np.arange(len(strip))[:, None] - strip.argmax(0)) <= 2
    y = (weights * np.arange(-k, k + 1)[:, None]).sum(0) / weights.sum(0).clip(1)
    x = np.linspace(-1, 1, len(y))
    fit = np.polyfit(x, y, 2)
    if np.std(y - np.polyval(fit, x)) > 0.55:
        return 0.0
    return float(abs(fit[0]))


def curves(atlas, im):
    return [(curvature(atlas, p.crop(im, atlas.r)), p) for p in atlas.candidates(im)]


def bend(atlas, p, shape):
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    expected = (x >= atlas.start) & (x < atlas.end) & (abs(y) <= 2)
    return project(atlas, p, expected, shape)


@dataclass
class AxisBackdrop:
    prior: Terminals
    reference: np.ndarray | None
    limit: float = 0.0

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = Terminals.learn(train, val, seed)
        if prior.limits is None:
            return cls(prior, None)
        frame = prior.prior.prior.prior.material.mass.frame
        views = [shift(gray(im), -frame.estimate(im)) for im in train[::3]]
        atlas = prior.prior.prior.model.atlas
        limit = max(
            (score for im in val for score, _ in curves(atlas, im)), default=0.0
        )
        return cls(prior, np.uint8(np.median(np.stack(views), axis=0)), limit)

    def masks(self, im):
        prior = self.prior.predict(im)
        out = {"prior": prior, "trim": prior, "bend": prior}
        if self.reference is None:
            return out
        axis = self.prior.prior.prior
        if not prior.any():
            atlas = axis.model.atlas
            rows = curves(atlas, im)
            if rows:
                score, p = max(rows, key=lambda a: a[0])
                if score > self.limit + 0.5:
                    out["bend"] = bend(atlas, p, im.shape)
            return out
        if not axis.prior.predict(im).any():
            frame = axis.prior.material.mass.frame
            background = register(gray(im), shift(self.reference, frame.estimate(im)))
            if not axis.predict(im).any() and np.mean(background[prior] > 60) > 0.10:
                out["trim"] = np.zeros_like(prior)
            else:
                out["trim"] = trim(prior, background, im)
        out["bend"] = out["trim"]
        return out

    def predict(self, im):
        return self.masks(im)["bend"]
