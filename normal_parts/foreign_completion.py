"""Fit normal silhouettes to coherent but unfamiliar material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .axis_completion import AxisCompletion, grid, intensity, poses
from .repeated_material import novelty


def fit(atlas, im, rare):
    # Exclude tiny isolated regions when measuring a candidate.
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(rare))
    if len(stats) < 2:
        return None
    ids = stats[:, 4]
    pts = np.column_stack(
        np.nonzero((labels > 0) & (ids[labels] >= max(8, ids[1:].max() * 0.08)))[::-1]
    )
    if len(pts) < 2:
        return None
    center = pts.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(pts.T))
    if not (0.7 * atlas.size[1] < np.sqrt(vals[1]) < 1.3 * atlas.size[1]):
        return None
    r = atlas.r
    xy = np.rint(center).astype(int)
    a = np.arctan2(*vecs[::-1, 1])
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    observed = cv.remap(
        np.float32(rare), np.float32(xy + np.stack([x, y], -1)), None, cv.INTER_NEAREST
    )
    template = np.clip(atlas.reference @ atlas.color, 0, 1)
    # Maximize overlap, with a second vote from the continuation.
    gray = intensity(im)
    best = -np.inf
    for theta in a + np.deg2rad(np.r_[-25:26:2, 155:206:2]):
        u = np.array([np.cos(theta), np.sin(theta)])
        mask = cv.remap(
            template, grid([2 * r, r], u * [1, -1], x, y), None, cv.INTER_LINEAR
        )
        t = cv.matchTemplate(np.pad(observed, 10), mask, cv.TM_CCORR)
        _, score, _, pos = cv.minMaxLoc(t)
        c = xy + pos - np.array([10, 10])
        wing = round(atlas.size[0])
        v, l = np.mgrid[-wing : wing + 1, atlas.start + 2 : atlas.end]
        strip = cv.remap(gray, grid(c, u, l, v), None, cv.INTER_LINEAR)
        ridge = (
            (strip[wing - 2 : wing + 3].max(0) - np.maximum(strip[0], strip[-1]))
            .clip(0, 100)
            .mean()
        )
        rank = score / len(pts) + 0.003 * ridge
        if rank > best:
            best = rank
            result = c, u, ridge
    c, u, ridge = result
    y, x = np.mgrid[: im.shape[0], : im.shape[1]]
    target = grid([2 * r, r], u * [1, -1], x - c[0], y - c[1])
    body = cv.remap(template, target, None, cv.INTER_LINEAR) > 0.15
    extension = (
        (target[..., 0] >= 2 * r + atlas.start)
        & (target[..., 0] < 2 * r + atlas.end)
        & (abs(target[..., 1] - r) < 1.9)
    )
    if not body.any():
        return None
    return (
        body | extension,
        float(ridge),
        (atlas.foreground(im) & body & ~rare).sum() / body.sum(),
        best,
    )


def loose(atlas, im, prior, raw):
    """Separate unexplained material from the expected high-confidence core."""
    if not raw.any() or not prior.any():
        return prior
    mass = atlas.foreground(im)
    size = atlas.foreground(atlas.reference).sum()
    core = mass & raw
    changed = not np.array_equal(prior, raw)
    if core.sum() < size * 0.65 or core.sum() > size * 2.7:
        return prior
    if not changed and core.sum() > 1.55 * size:
        return prior
    if changed and (mass & prior).sum() > 0.6 * size:
        # Keep low-confidence boundary pixels that adjoin the dense core.
        color = im @ atlas.color
        kept = prior & (color > 0.16)
        pieces = cv.morphologyEx(
            np.uint8(kept), cv.MORPH_CLOSE, np.ones((5, 5), "uint8")
        )
        _, labels, stats, _ = cv.connectedComponentsWithStats(pieces)
        local = (labels > 0) & (stats[labels, 4] > 0.1 * size)
        if local.sum() > 0.6 * size:
            return local
    if raw.sum() > size * 5 or (changed and prior.sum() < size * 1.5):
        return prior
    items = list(poses(core, 1))
    if not items or not 0.75 * size < items[0].area < 1.3 * size:
        return prior
    p = items[0]
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    coord = grid([0, 0], p.axis * [1, -1], xx - p.center[0], yy - p.center[1])
    a, b = coord.transpose(2, 0, 1)
    occupied = (abs(a) < atlas.start + atlas.size[0]) & (abs(b) < atlas.size[1] * 1.3)
    occupied |= (abs(a) < atlas.end) & (abs(b) < atlas.size[0])
    residual = raw & ~occupied
    pieces = cv.morphologyEx(
        np.uint8(residual), cv.MORPH_CLOSE, np.ones((5, 5), "uint8")
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(pieces)
    if len(stats) < 2:
        return prior
    target = labels == 1 + stats[1:, 4].argmax()
    return target if target.sum() > 0.5 * size else prior


@dataclass
class ForeignCompletion:
    prior: AxisCompletion

    @classmethod
    def learn(cls, train, val, seed=42):
        return cls(AxisCompletion.learn(train, val, seed))

    def masks(self, im):
        prior = self.prior.predict(im)
        out = {"prior": prior, "shape": prior, "loose": prior}
        if self.prior.model is None or not prior.any():
            return out
        atlas = self.prior.model.atlas
        material = self.prior.prior.material
        rare = novelty(material.unseen, im)
        if np.array_equal(prior, rare):
            result = fit(atlas, im, rare)
            if result is not None:
                mask, ridge, known, quality = result
                if ridge > self.prior.model.weak and known < 0.10 and quality > 1:
                    out["shape"] = out["loose"] = mask
        else:
            raw = self.prior.prior.prior.predict(im)
            out["loose"] = loose(atlas, im, prior, raw)
        return out

    def predict(self, im):
        return self.masks(im)["loose"]
