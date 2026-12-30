"""Measure learned foreground between two recurring, separated regions."""

import cv2 as cv
import numpy as np

from .site_border_link import BorderResponse

POLICIES = (
    "weighted",
    "full",
    "typical",
    "stable_full",
    "stable_typical",
    "missing_only",
)


def gap(ref):
    if len(ref) != 2:
        return None
    axis = int(np.argmax(np.ptp(ref[:, :2], axis=0)))
    left, right = ref[np.argsort(ref[:, axis])]
    x0 = int(np.ceil(left[axis] + left[axis + 2] / 2))
    x1 = int(np.floor(right[axis] - right[axis + 2] / 2))
    return (axis, x0, x1) if x0 < x1 else None


def span_predictions(fg, x0, x1, n, m):
    """Compare full and stable columns with full and typical missing areas."""
    strip = fg[:, :, x0:x1]
    mass = strip.astype("f").sum(1) / 255
    dev = mass[:n].std(0)
    stable = dev <= np.median(dev)
    typical = strip[:n].mean(0)
    threshold = cv.threshold(typical.astype("B"), 0, 255, cv.THRESH_OTSU)[0]
    out = []
    for keep in [np.ones_like(stable), stable]:
        values = np.median(mass[:, keep], 1)
        low = values[n + m :] < values[: n + m].min()
        high = values[n + m :] > values[: n + m].max()
        for prior in [np.ones_like(typical, bool), typical > threshold]:
            pred = np.zeros_like(fg[n + m :], bool)
            pred[low, :, x0:x1] = prior
            pred[high, :, x0:x1] = strip[n + m :][high] > 127
            out.append(pred)
    missing = out[-1].copy()
    missing[low, :, x0:x1] &= strip[n + m :][low] <= 127
    return np.stack([*out, missing], 1)


def compare(mask, ref, train, val, test, seed):
    bounds = gap(ref)
    if bounds is None or mask.any(axis=(1, 2)).all():
        return np.repeat(mask[:, None], len(POLICIES), axis=1)
    axis, x0, x1 = bounds
    model = BorderResponse.learn(train, seed, centered=True, cap=4)
    fg = np.stack([model(im) for block in (train, val, test) for im in block])
    if axis:
        fg = fg.transpose(0, 2, 1)
    proposals = span_predictions(fg, x0, x1, len(train), len(val))
    if axis:
        proposals = proposals.transpose(0, 1, 3, 2)
    occupied = mask.any(axis=(1, 2))
    proposals[occupied] = mask[occupied, None]
    return np.concatenate([mask[:, None], proposals], axis=1)
