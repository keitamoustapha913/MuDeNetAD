"""Compare synthetic shape coverage and spatial averaging on moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_curved as curved
from .site_interior import crops


def mixed_edit(c, rng):
    if rng.random() < 0.5:
        return curved.simulate(c, rng)
    h, w = c.shape[:2]
    yy, xx = np.mgrid[:h, :w] - h / 2
    u = xx - rng.uniform(-12, 12)
    v = yy - rng.uniform(-12, 12)
    radius = rng.uniform(1.5, 8)
    d = radius - np.hypot(u, v * rng.uniform(0.65, 1.5))
    d += rng.uniform(0, 1.2) * cv.resize(
        rng.standard_normal((10, 10)).astype("f"), (w, h), interpolation=cv.INTER_CUBIC
    )
    alpha = np.clip(d * rng.uniform(0.45, 2) + 0.5, 0, 1)
    if rng.random() < 0.3:
        alpha *= 0
    dark = c * rng.uniform(0.12, 0.85) + rng.uniform(-10, 10, 3)
    out = c + (dark - c) * alpha[..., None]
    return out.clip(0, 255).astype("uint8"), alpha.astype("f")


WIDTHS = (1, 3, 7, 13)


def responses(m):
    return np.array([curved.peak(cv.blur(m, (w, w))) for w in WIDTHS])


def raw_maps(net, images):
    for _, _, raw in curved.fields(net, images):
        yield raw


def choose_width(net, limits, validation):
    """Choose one width on edits to healthy validation crops, without test feedback."""
    rng = np.random.default_rng(83)
    edits = [mixed_edit(curved.reduce_crop(c), rng) for c in validation]
    good = [(im, mask > 0.5) for im, mask in edits if (mask > 0.5).any()]
    if not good:
        return 0
    data = torch.from_numpy(np.stack([curved.channels(im) for im, _ in good]))
    total = np.zeros(len(WIDTHS))
    with torch.no_grad():
        prob = torch.cat([net(x)[:, 0].sigmoid() for x in data.split(32)]).numpy()
    for m, (_, truth) in zip(prob, good, strict=True):
        mask = curved.outline(m)
        dice = 2 * (mask & truth).sum() / (mask.sum() + truth.sum())
        total += (responses(m) > limits) * dice
    return int(total.argmax())


@dataclass
class ScaleModel:
    net: torch.nn.Module
    limits: np.ndarray
    selected: int

    @classmethod
    def calibrate(cls, net, train, val):
        limits = np.max([responses(m) for m in raw_maps(net, train + val)], axis=0)
        return cls(net, limits, choose_width(net, limits, val))

    def decisions(self, m):
        flags = responses(m) > self.limits
        return flags[-1], flags[self.selected], flags.any()


@dataclass
class Mixed:
    support: object
    models: tuple
    names = (
        "curve_wide",
        "curve_selected",
        "curve_any",
        "mixed_wide",
        "mixed_selected",
        "mixed_any",
        "mixed_fallback",
    )

    @classmethod
    def learn(cls, base, train, val, seed):
        if base is None:
            return None
        a = [crop for im in train for _, crop in crops(im, base.support)]
        b = [crop for im in val for _, crop in crops(im, base.support)]
        net = curved.fit(a, seed, edit=mixed_edit)
        return cls(
            base.support, tuple(ScaleModel.calibrate(m, a, b) for m in (base.net, net))
        )

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        result = [np.zeros_like(prior) for _ in self.names]
        parts = list(crops(image, self.support))
        r = self.support.scale
        for i, model in enumerate(self.models):
            maps = raw_maps(model.net, [c for _, c in parts])
            for ((x, y), _), m in zip(parts, maps, strict=True):
                votes = model.decisions(m)
                if any(votes):
                    local = (
                        cv.resize(curved.outline(m).astype("f"), (2 * r, 2 * r)) > 0.5
                    )
                    if i == 0 and votes[0]:
                        # Preserve the earlier curved detector's smoothed outline.
                        smooth = curved.outline(cv.blur(m, (13, 13))).astype("f")
                        result[-1][y - r : y + r, x - r : x + r] |= (
                            cv.resize(smooth, (2 * r, 2 * r)) > 0.5
                        )
                    for j, active in enumerate(votes):
                        if active:
                            result[3 * i + j][y - r : y + r, x - r : x + r] |= local
        if not result[-1].any():
            result[-1] = result[-2].copy()
        return result
