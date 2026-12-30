"""Learn a repeating texture and check continuity at inventory endpoints."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_pair_accounting as accounting
from .data import load_normals, read

POLICIES = ("tint_context", "sustained_error", "interrupted_span")


def sample(image, sizes, unit):
    pair = accounting.locate(image, sizes)
    if pair is None:
        return None
    y, x = np.mgrid[-18:19, :64]
    views = []
    for line in pair:
        candidates = []
        for a, b in (line, line[::-1]):
            u = (b - a) / np.linalg.norm(b - a)
            v = u[::-1] * [1, -1]
            grid = a + (x[..., None] * u + y[..., None] * v) * (unit / 23)
            crop = cv.remap(image, grid.astype("f"), None, cv.INTER_LINEAR).mean(-1)
            candidates.append(crop)
        # Compare the wider end regions to orient both bodies from the free end.
        idx = np.argmin([c[3:34, 4:23].mean() for c in candidates])
        if idx:
            line[:] = line[::-1].copy()
        views.append(candidates[idx][9:28, 4:])
    return pair, np.stack(views)


def errors(views, lag):
    return abs(views[..., lag:] - views[..., :-lag]).mean(-2)


def statistics(views, lag):
    error = errors(views, lag)
    quarter = max(1, error.shape[-1] // 4)
    light = np.lib.stride_tricks.sliding_window_view(views.mean(-2), quarter, axis=-1)
    return error.mean(-1), np.percentile(error, 25, axis=-1), light.mean(-1).min(-1)


def project(shape, line, start, length, width):
    a, b = line
    axis = (b - a) / np.linalg.norm(b - a)
    side = axis[::-1] * [1, -1] * width / 2
    a = a + axis * start
    b = a + axis * length
    corners = np.rint([a + side, b + side, b - side, a - side]).astype("i")
    return cv.fillConvexPoly(np.zeros(shape, "B"), corners, 1) > 0


@dataclass
class Repeat:
    lag: int
    mean: float
    sustained: float
    dark: float

    @classmethod
    def learn(cls, train, val):
        if min(len(train), len(val)) < 8:
            return None
        train = np.stack(train)
        profile = np.array([np.median(errors(train, k).mean(-1)) for k in range(1, 11)])
        lag = int(profile.argmin()) + 1
        if lag in (1, len(profile)):
            return None
        avg, low, dark = statistics(np.concatenate((train, np.stack(val))), lag)
        return cls(lag, avg.max(), low.max(), np.percentile(dark, 1))

    def predict(self, shape, pair, views, sizes, unit):
        avg, low, dark = statistics(views, self.lag)
        abnormal = avg > self.mean
        if not abnormal.any():
            return None, None
        if (abnormal & (low > self.sustained)).any():
            j = np.argmax(np.where(abnormal, low, -np.inf))
            mask = project(
                shape, pair[j], 0, (views.shape[-1] - self.lag) * unit / 23, unit
            )
            return mask, mask
        # A dark interruption in the apparent longer body can join a short
        # body to a separate object. Both short bodies could be the substitute.
        j = np.argmax(sizes)
        if not abnormal[j] or dark[j] >= self.dark:
            return None, None
        if np.linalg.norm(pair[0, 1] - pair[1, 1]) < unit:
            return None, None
        masks = [
            project(shape, line[::-1], min(sizes), np.ptp(sizes), unit) for line in pair
        ]
        return None, masks[0] | masks[1]


def inspect(root, paths, areas, reviewer, *, reference=None):
    sizes, unit = reviewer.sizes, reviewer.unit
    if len(sizes) != 2 or unit <= 0 or min(sizes) <= 64 * unit / 23:
        return

    def bank(folder):
        return [
            r[1]
            for im in load_normals(root / folder / "good")
            if (r := sample(im, sizes, unit)) is not None
        ]

    train = bank("train")
    model = Repeat.learn(train, bank("validation"))
    if model is None:
        return
    if reference is not None:
        reference.extend((model.lag, np.median(np.stack(train).mean((-1, -2)))))
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        im = read(path)
        row = sample(im, sizes, unit)
        yield (
            (None, None)
            if row is None
            else model.predict(im.shape[:2], *row, sizes, unit)
        )
