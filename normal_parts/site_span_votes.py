"""Compare variant predictions from a central gap and the two regions beside it."""

import cv2 as cv
import numpy as np

from . import discovery
from .site_gap_mass import gap
from .site_part_vote import classify

POLICIES = (
    "part_vote",
    "foreground",
    "gap",
    "difference",
    "wide",
    "neural",
    "size_check",
    "color_check",
    "both_checks",
    "both_first",
)


def measure_link(images, ref, n):
    """Orient the pair and use the central half of the gap for appearance."""
    ax, lo, hi = gap(ref)
    x = images.transpose(0, 2, 1, 3) if ax else images
    d = (hi - lo) // 4
    left, right = lo + d, hi - d
    hist = np.stack([discovery.histogram(im[:, left:right]) for im in x])
    sat = np.ptp(x, axis=3)
    th = cv.threshold(sat[:n].reshape(-1, x.shape[2]), 0, 255, cv.THRESH_OTSU)[0]
    fg = sat > th
    proj = fg.sum(1)
    sizes = np.stack([proj[:, :left].max(1), proj[:, right:].max(1)], 1)
    return ax, hist, fg, proj, sizes, left, right


def linkmask(fg, proj, sizes, left, right, expected, votes):
    """Mark the span and the difference between competing size predictions."""
    yy, xx = np.indices(fg.shape)
    starts = []
    ends = []
    centers = []
    for i, (l, h) in enumerate([(0, left), (right, len(proj))]):
        ids = np.flatnonzero(proj[l:h] >= 0.65 * sizes[i]) + l
        starts.append(ids.min())
        ends.append(ids.max())
        centers.append(np.mean(np.where(fg[:, ids])[0]))
    span = fg & (xx > ends[0]) & (xx < starts[1])
    region = fg.copy()
    delta = np.zeros_like(fg)
    wide = np.zeros_like(fg)
    for i, (a, b, cy) in enumerate(zip(starts, ends, centers, strict=True)):
        width = b + 1 - a
        values = expected[votes, i]
        dist = np.abs(yy - cy)
        diff = (dist >= values.min() / 2) & (dist < values.max() / 2)
        delta |= diff & (xx >= a) & (xx <= b)
        wide |= diff & (xx >= a - width / 2) & (xx <= b + width / 2)
    return np.stack([region, span, span | delta, span | wide])


def plausible(hist, sizes, labels, scene, pred, m):
    """Test individual observations against the range of their predicted group."""
    n = len(labels)
    h = n + m
    valid = np.ones_like(sizes, bool)
    err = np.zeros(len(scene))
    for j in np.unique(labels):
        typical = np.median(hist[:n][labels == j], axis=0)
        err[scene == j] = np.linalg.norm(hist[scene == j] - typical, axis=1)
        group = sizes[:h][scene[:h] == j]
        valid &= (pred != j) | ((sizes >= group.min(0)) & (sizes <= group.max(0)))
    return valid[h:].all(1), err[h:] <= err[:h].max()


def compare(images, ref, n, m, seed):
    h = n + m
    empty = np.zeros((len(images) - h, 8, *images.shape[1:3]), bool)
    bounds = gap(ref)
    if bounds is None or bounds[1] <= 0 or bounds[2] >= images.shape[2 - bounds[0]]:
        return empty
    labels = discovery.appearance_modes(images[:n], seed)
    if not labels.max():
        return empty
    ax, hist, fg, proj, sizes, left, right = measure_link(images, ref, n)
    scene = classify(hist, labels, seed)
    if not np.array_equal(scene[:n], labels):
        return empty
    expected = np.stack(
        [np.median(sizes[:n][labels == i], 0) for i in np.unique(labels)]
    )
    direct = np.abs(sizes[:, None, :] - expected).argmin(1)
    learned = np.stack([classify(d[:, None], labels, seed) for d in sizes.T], 1)

    def predict(pred):
        out = np.zeros((len(images) - h, 4, *fg.shape[1:]), bool)
        if (pred[:h] == scene[:h, None]).all():
            for i in range(h, len(images)):
                if (pred[i] == scene[i]).all() or (sizes[i] == 0).any():
                    continue
                votes = np.r_[pred[i], scene[i]]
                out[i - h] = linkmask(
                    fg[i], proj[i], sizes[i], left, right, expected, votes
                )
        return out

    wide = predict(learned)[:, 3]
    size_ok, color_ok = plausible(hist, sizes, labels, scene, learned, m)
    checks = np.stack([np.ones_like(size_ok), size_ok, color_ok, size_ok & color_ok], 1)
    result = np.concatenate(
        [predict(direct), wide[:, None] & checks[:, :, None, None]], 1
    )
    return result.transpose(0, 1, 3, 2) if ax else result


def combine(previous, counts):
    base = previous[:, None]
    last = counts[:, -1:]
    return np.concatenate(
        [
            base,
            np.where(base[:, :, :1] == 0, counts, base),
            np.where(last[:, :, :1] > 0, last, base),
        ],
        1,
    )
