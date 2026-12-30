"""Estimate the normal travel of a boundary between two learned materials."""

import cv2 as cv
import numpy as np


def splits(probs, cell, first, second):
    """Choose the cut with maximum total class support on the two sides."""
    a = probs[..., first] * cell
    b = probs[..., second] * cell
    gains = (a - b).sum(2).cumsum(1)
    cuts = gains.argmax(1) + 1
    before = (np.arange(len(cell))[None, :, None] < cuts[:, None, None]) & cell
    after = cell & ~before
    n = before.sum((1, 2))
    m = after.sum((1, 2))
    quality = np.minimum(
        (a * before).sum((1, 2)) / n.clip(1),
        (b * after).sum((1, 2)) / m.clip(1),
    )
    return cuts, quality, np.minimum(n, m)


def proposals(normal, test, cell, regions, children):
    """Measure departures from the healthy range along the main separation axis."""
    centers = np.stack([np.argwhere(cell & regions[k]).mean(0) for k in children])
    axis = int(np.abs(centers[0] - centers[1]).argmax())
    first, second = np.asarray(children)[centers[:, axis].argsort()]
    if axis:
        cell = cell.T
        normal = normal.swapaxes(1, 2)
        test = test.swapaxes(1, 2)
    ref, fit, size = splits(normal, cell, first, second)
    if not len(ref) or fit.min() <= 0.5 or size.min() == 0:
        return {}
    low, high = ref.min(), ref.max()
    cuts, quality, smaller = splits(test, cell, first, second)
    eligible = (
        ((cuts < low) | (cuts > high))
        & (smaller >= size.min() / 2)
        & (quality >= fit.min() - np.ptp(fit) / 2)
    )
    result = {}
    rows = np.arange(len(cell))[:, None]
    for i in np.flatnonzero(eligible):
        early = cuts[i] < low
        expanding = second if early else first
        outside = rows < low if early else rows >= high
        # Use the same patch smoothing as the original material review.
        mask = cell & outside & (cv.blur(test[i, ..., expanding], (5, 5)) > 0.45)
        if mask.any():
            result[i] = mask.T if axis else mask
    return result


def refine(changes, normal, test, cell, regions, children, alerts):
    """Keep warnings in other compartments and whole-material decisions."""
    for i, mask in proposals(normal, test, cell, regions, children).items():
        if alerts[i].sum() != alerts[i, children].sum():
            continue
        if alerts[i].any():
            prior = changes.get(i)
            if prior is None or not prior.any() or (prior & ~cell).any():
                continue
            if any(np.all(prior[regions[k]]) for k in children):
                continue
        changes[i] = mask if alerts[i].any() else mask | changes.get(i, False)
