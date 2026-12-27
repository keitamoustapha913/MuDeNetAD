"""Estimate gradual changes in material appearance from aligned normal profiles."""

import cv2 as cv
import numpy as np

from .data import pose, translate
from .discovery import appearance_modes
from .site_fill import frame


def profiles(train, query, n, rot, base):
    labels = appearance_modes(train)
    template, fg = frame(train, labels, rot, base)
    mask = np.rot90(fg, rot)
    rows = np.flatnonzero((mask.sum(1) >= 5) & (np.arange(len(mask)) >= base))
    if len(rows) < 7:
        return None

    def extract(images):
        shifts = [pose(im, template) for im in images]
        aligned = np.stack(
            [
                np.rot90(translate(im, s), rot)
                for im, s in zip(images, shifts, strict=True)
            ]
        )
        return np.stack([np.median(aligned[:, y, mask[y]], 1) for y in rows], 1), shifts

    x, _ = extract(train)
    q, shifts = extract(query)
    means = np.stack([np.median(x[labels == j], 0) for j in np.unique(labels)])
    d = np.linalg.norm(q[:, None] - means, axis=-1)
    near = d.min(1)
    scale = np.percentile(near[:n], 95, axis=0).clip(8)
    return rows, mask, shifts, near / scale


def bands(z):
    # A short median filter suppresses isolated edges.
    filt = np.median(np.lib.stride_tricks.sliding_window_view(z, 5, axis=1), axis=-1)
    return np.stack([part.max(1) for part in np.array_split(filt, 3, axis=1)], 1)


def proposals(train, q, n, meta):
    _, rot, base, _ = meta
    result = profiles(train, q, n, rot, base)
    if result is None:
        return None
    rows, mask, shifts, z = result
    scores = bands(z)
    ratio = scores[n:] / scores[:n].max(0).clip(1)
    y = np.arange(len(mask))[:, None]
    visible = mask & (y >= base)
    result = []
    for shift in shifts[n:]:
        options = []
        for a, b in [(0, 1), (0, 1 / 3), (0, 2 / 3), (2 / 3, 1)]:
            region = (
                visible
                & (y >= rows[int(a * len(rows))])
                & (y <= rows[int(b * len(rows)) - 1])
            )
            options.append(
                translate(np.rot90(region.astype("f"), -rot), -np.array(shift))
            )
        result.append(options)
    return ratio.round(5), np.array(result)


def select(ratios, level, method="continuous"):
    if not level:
        return None
    a, b, c = ratios
    if method == "either":
        return 0 if max(a, c) > 2 else None
    if method == "ends":
        return 0 if min(a, c) > 2 else None
    if method == "split":
        if a > 2:
            return 0 if c > 2 else (2 if b > 1 else 1)
        return 3 if c > 2 else None
    if method != "continuous":
        raise ValueError("Unknown material policy")
    return 0 if min(a, b, c) > 2 else None


def stable(scores):
    if scores["42"][2][1] != scores["7"][2][1]:
        return np.zeros(len(scores["42"][0]), bool)
    return np.logical_and.reduce(
        [(np.abs(v[0]) <= 1) & ~np.asarray(v[1], bool) for v in scores.values()]
    )


def inspect(train, val, photos, prior):
    from .site_fill import learn
    from .site_hide import describe

    x = np.stack([describe(im) for im in train])
    query = np.stack([describe(im) for images in (val, photos) for im in images])
    n = len(val)
    scores = {}
    for s in (42, 7):
        result = learn(x, query, n, s)
        if result is None:
            yield from prior
            return
        scores[str(s)] = result[0], result[1], result[3]
    output = proposals(x, query, n, scores["42"][2])
    if output is None:
        yield from prior
        return
    ratios, fields = output
    for old, v, f, ok in zip(prior, ratios, fields, stable(scores), strict=True):
        j = select(v, ok)
        yield old if j is None else cv.resize(f[j], old.shape[::-1]) > 0.5
