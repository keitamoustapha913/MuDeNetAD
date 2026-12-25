"""Check locally registered endpoints and constrain fragment completion."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .axis_completion import Pose, grid, intensity
from .foreign_completion import ForeignCompletion


def ends(atlas, view):
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    core = np.float32(atlas.foreground(view))
    ref = atlas.reference @ atlas.color > 0.5
    # Compare each extremity independently, allowing small translation.
    pad = max(1, round(atlas.size[0] * 0.7))
    observed = np.pad(core, pad)
    results = []
    for sign in (-1, 1):
        region = ref & (sign * x > r * 0.3)
        weights = np.float32(region * abs(y))
        _, score, _, pos = cv.minMaxLoc(
            cv.matchTemplate(observed, weights, cv.TM_CCORR)
        )
        results.append((round(weights.sum() - score), np.array(pos) - pad))
    return results


def project(atlas, p, mask, shape):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    mapping = grid(
        [2 * atlas.r, atlas.r], p.axis * [1, -1], xx - p.center[0], yy - p.center[1]
    )
    return cv.remap(np.uint8(mask), mapping, None, cv.INTER_NEAREST) > 0


def missing_end(atlas, p, sign, delta, shape):
    r = atlas.r
    _, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    expected = (atlas.reference @ atlas.color > 0.18) & (sign * x > atlas.start * 0.66)
    return project(
        atlas,
        Pose(
            p.center + delta[0] * p.axis + delta[1] * p.axis[::-1] * [-1, 1],
            p.axis,
            p.spread,
            p.area,
        ),
        expected,
        shape,
    )


def local_direction(atlas, im, p):
    """Measure continuity close to a fragment, before a potential occlusion."""
    axis = p.axis[::-1] * [-1, 1]
    angles = np.arctan2(axis[1], axis[0]) + np.deg2rad(np.r_[-25:26, 155:206])
    u = np.column_stack([np.cos(angles), np.sin(angles)])
    d = atlas.size[0]
    rays = (
        p.center
        + u[:, None] * np.arange(round(d) + 1, round(atlas.size[1]) + 1)[None, :, None]
    )
    wing = u[:, ::-1] * [-1, 1] * d * 0.66
    gray = intensity(im)
    left, mid, right = [
        cv.remap(gray, np.float32(rays + t * wing[:, None]), None, cv.INTER_LINEAR)
        for t in [-1, 0, 1]
    ]
    score = (mid - (left + right) * 0.5).clip(0, 100).mean(1)
    return u[score.argmax()]


def fragment(atlas, im, p, old):
    pose = atlas.recover(im, p)
    if p.spread[1] < 0.6 * atlas.size[1]:
        local = local_direction(atlas, im, p)
        if pose.axis @ local < 0:
            pose.axis = local
            pose.center = p.center - local * atlas.size[1]
        r = atlas.r
        _, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
        expected = (atlas.reference @ atlas.color > 0.14) & (x < atlas.size[0] * 1.3)
        return project(atlas, pose, expected, im.shape)
    # A divider crossing the proposed continuation limits where a missing
    # extension could lie. Avoid clearing the adjacent foreground.
    view = pose.crop(im, atlas.r)
    r = atlas.r
    start = atlas.start - round(atlas.size[0])
    strip = intensity(view)[r - 3 : r + 4, 2 * r + start : 2 * r + atlas.end]
    walls = np.flatnonzero((strip > 60).mean(0) > 0.8)
    if len(walls) and walls[0] < atlas.size[0] and np.mean(strip[:, :4]) > 90:
        yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
        along = (xx - pose.center[0]) * pose.axis[0] + (
            yy - pose.center[1]
        ) * pose.axis[1]
        return old & (along < atlas.start)
    if np.max(strip[:, :8]) < 55:
        y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
        # If both the near attachment and the line are missing, retain a
        # continuation until the first substantial crossing.
        crossing = np.flatnonzero((strip > 60).mean(0) > 0.35)
        stop = start + crossing[0] if len(crossing) else atlas.end
        addition = (x >= atlas.start - 2) & (x < stop) & (abs(y) <= 2)
        return old | project(atlas, pose, addition, im.shape)
    return old


@dataclass
class Terminals:
    prior: ForeignCompletion
    limits: np.ndarray | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = ForeignCompletion.learn(train, val, seed)
        if prior.prior.model is None:
            return cls(prior, None)
        atlas = prior.prior.model.atlas
        values = [
            [score for score, _ in ends(atlas, p.crop(im, atlas.r))]
            for im in val
            for p in atlas.candidates(im)
        ]
        return cls(prior, np.max(values, axis=0))

    def masks(self, im):
        prior = self.prior.predict(im)
        out = {"prior": prior, "fragment": prior, "ends": prior}
        if self.limits is None:
            return out
        model = self.prior.prior.model
        atlas = model.atlas
        poses = atlas.candidates(im)
        if len(poses) != atlas.count:
            return out
        if prior.any():
            p = min(poses, key=lambda q: q.spread[1])
            if (
                p.spread[1] < model.short
                and not self.prior.prior.prior.predict(im).any()
            ):
                out["ends"] = out["fragment"] = fragment(atlas, im, p, prior)
            return out
        best = 1.0
        for p in poses:
            view = p.crop(im, atlas.r)
            for i, (score, delta) in enumerate(ends(atlas, view)):
                ratio = score / max(1, self.limits[i] + atlas.size[0])
                if ratio > best:
                    best = ratio
                    out["ends"] = missing_end(atlas, p, 2 * i - 1, delta, im.shape)
        return out

    def predict(self, im):
        return self.masks(im)["ends"]
