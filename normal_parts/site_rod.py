"""Resolve paired missing-end warnings from the texture of the remaining shaft."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_dense import teachers
from .extent_sets import modes, proposals
from .mobile_tip import footprint, train_net


def views(im, ends, offsets, radius):
    unit = ends[::-1] - ends
    unit = unit / np.linalg.norm(unit, axis=1)[:, None]
    side = unit[:, ::-1] * [1, -1]
    y, x = np.mgrid[-radius : radius + 1, : 3 * radius]
    grid = (
        ends[:, None, None]
        + unit[:, None, None] * (x[..., None] + np.array(offsets)[:, None, None, None])
        + side[:, None, None] * y[..., None]
    )
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return cv.remap(
        gray, grid.reshape(-1, 3 * radius, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(2, 2 * radius + 1, 3 * radius)


def examples(images, sizes, radius):
    return [
        views(im, pair, [0, 0], radius)
        for im in images
        if (pairs := teachers(im, sizes)) is not None
        for pair in pairs
        if np.linalg.norm(pair[0] - pair[1]) > radius
    ]


@torch.no_grad()
def scores(net, crops):
    x = torch.from_numpy(crops.copy()).float().flatten(0, 1)[:, None] / 128 - 1
    return net(x).numpy().reshape(-1, 2)


def candidates(mask, radius):
    if not mask.any():
        return None
    n, labels, _, centers = cv.connectedComponentsWithStats(mask.astype("B"))
    if n != 3:
        return None
    for i, center in enumerate(centers[1:], 1):
        disk = np.zeros(mask.shape, "B")
        cv.circle(disk, tuple(np.rint(center).astype(int)), radius, 1, -1)
        if not np.array_equal(disk, labels == i):
            return None
    return labels, centers[1:]


@dataclass
class Rod:
    net: object
    radius: int
    width: int
    margin: float
    names = ("rod_forced", "rod_confident")

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        r = 2 * area.inv.pop.radius
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2 or r < 4:
            return None
        rows = examples(train[::3], sizes, r)
        checks = examples(val, sizes, r)
        if min(len(rows), len(checks)) < 16:
            return None
        rows = np.stack(rows)
        try:
            width = round(2 * footprint(rows, 0))
        except ValueError:
            return None
        inset = round(0.3 * r)
        shift = width + inset
        if width < r // 2 or shift + inset + width > 3 * r:
            return None

        def core(a):
            b = a[:, :, r // 2 : 2 * r - r // 2 + 1]
            return np.stack(
                [
                    b[:, 0, :, shift + inset : shift + inset + width],
                    b[:, 1, :, inset : inset + width],
                ],
                1,
            )

        net = train_net(core(rows), seed)
        s = scores(net, core(np.stack(checks)))
        return cls(net, r, width, max(0.0, float((s[:, 1] - s[:, 0]).max())))

    def options(self, im, prior):
        pair = candidates(prior, self.radius)
        if pair is None:
            return [prior, prior]
        labels, ends = pair
        r = self.radius
        # The enclosure detector places its disks half a radius beyond the shaft.
        offset = r / 2 + round(0.3 * r)
        crop = views(im, ends, [offset, offset], r)[
            :, r // 2 : 2 * r - r // 2 + 1, : self.width
        ]
        a, b = scores(self.net, crop[None])[0]
        if a == b:
            return [prior, prior]
        selected = labels == (1 if a > b else 2)
        return [selected, selected if abs(a - b) > self.margin else prior]
