"""Learn appearance, motion envelopes and swaps of registered components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .conflict_pixels import ordered, partition
from .context_views import collect, features, observe
from .frame_offset import FrameOffset
from .landmark_pair import ViewNet


def extent(patches, labels):
    # The darkest class mean suppresses bright surroundings that change by variant.
    typical = np.stack([patches[labels == i].mean(0) for i in np.unique(labels)]).min(0)
    mask = partition(typical)
    n = len(mask)
    middle = mask[n // 3 : 2 * n // 3, n // 3 : 2 * n // 3]
    if middle.mean() < 0.5:
        mask = ~mask
    _, ids, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    index = np.bincount(ids[n // 3 : 2 * n // 3, n // 3 : 2 * n // 3].ravel())[1:]
    if not len(index) or not index.max():
        return None
    x, y, w, h, _ = stats[1 + index.argmax()]
    if x <= 0 or y <= 0 or x + w >= n or y + h >= n:
        return None
    return np.array([x, y]) - n // 2, np.array([x + w, y + h]) - n // 2


def rectangle(mask, lo, hi):
    x, y = np.maximum(0, np.rint(lo).astype(int))
    u, v = np.maximum(0, np.rint(hi).astype(int))
    mask[y:v, x:u] = True


@dataclass
class RoleExchange:
    frame: FrameOffset
    net: ViewNet
    low: np.ndarray
    high: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    visibility: float

    @classmethod
    def learn(cls, model, train, val, rows, seed):
        if model.pattern is None:
            return None
        field = model.field
        c, r = field.centers, field.radius
        frame = FrameOffset.learn(train)

        def examples(images, split):
            points = np.stack([ordered(c, row[:-1, :2]) for row in rows[split]])
            patches, hist = collect(images, points, c, r)
            offsets = np.stack([frame.estimate(im) for im in images])
            return (
                features(patches).reshape(-1, 576),
                hist,
                points,
                points - c - offsets[:, None],
            )

        x, hist, points, a = examples(train, "train")
        v, _, _, b = examples(val, "val")
        with torch.random.fork_rng(devices=[]):
            net = ViewNet.fit(x, np.tile(np.arange(len(c)), len(train)), seed)
        if not np.array_equal(net.classify(v), np.tile(np.arange(len(c)), len(val))):
            return None
        labels = cdist(hist, field.modes).argmin(1)
        patches = np.stack(
            [
                [
                    cv.getRectSubPix(
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                        (3 * r, 3 * r),
                        tuple(np.float32(pt)),
                    )
                    for pt in ps
                ]
                for im, ps in zip(train, points, strict=True)
            ]
        )
        bounds = [extent(p, labels) for p in patches.transpose(1, 0, 2, 3)]
        if any(bound is None for bound in bounds):
            return None
        starts, ends = np.stack(bounds).transpose(1, 0, 2)
        deltas = np.concatenate([a, b])
        return cls(
            frame,
            net,
            deltas.min(0),
            deltas.max(0),
            starts,
            ends,
            model.pattern.visibility,
        )

    @staticmethod
    def familiar(model, image, row):
        field = model.field
        hist = observe(image, ordered(field.centers, row[:-1, :2]), field.radius)[1]
        return (
            cdist(hist[None], model.context.observations).min()
            <= 2 * model.context.limit
        )

    def proposals(self, model, image, row):
        field = model.field
        expected = field.centers + self.frame.estimate(image)
        ids = linear_sum_assignment(cdist(expected, row[:-1, :2]))[1]
        visible = row[ids, 2] >= self.visibility
        points = row[ids, :2]
        patches = observe(image, points, field.radius)[0]
        kinds = self.net.classify(features(patches[None])[0])
        roles = np.arange(len(expected))
        swap = (
            visible.all()
            and np.array_equal(np.sort(kinds), roles)
            and (kinds != roles).any()
        )
        delta = points - expected
        padding = max(image.shape[:2]) / 96
        shifted = ((delta < self.low - padding) | (delta > self.high + padding)).any(1)
        alert = ~visible
        if swap:
            alert |= kinds != roles
        elif visible.all():
            alert |= shifted
        if not alert.any():
            return {}
        prior = np.zeros(image.shape[:2], bool)
        actual = np.zeros_like(prior)
        for j in np.flatnonzero(alert):
            rectangle(
                prior,
                expected[j] + self.starts[j] + self.low[j],
                expected[j] + self.ends[j] + self.high[j],
            )
            if visible[j]:
                k = kinds[j] if swap else j
                rectangle(actual, points[j] + self.starts[k], points[j] + self.ends[k])
        mode = "swap" if swap else "shift" if visible.all() else "missing"
        return {mode: prior | actual, "expected": prior, "roles": prior | actual}
