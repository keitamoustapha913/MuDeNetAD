"""Find regions whose outline persists across changes in illumination threshold."""

import cv2 as cv
import numpy as np


def levels(images):
    sample = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in images])
    center = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    return np.linspace(center / 2, center * 1.5, 11)


def regions(image, mask, thresholds):
    if not mask.any() or mask.mean() > 0.05:
        return
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    area = mask.sum()
    previous = None
    for level in thresholds:
        binary = cv.morphologyEx(np.uint8(gray > level), cv.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv.connectedComponentsWithStats(binary)
        sizes = stats[:, 4]
        hits = np.bincount(labels[mask], minlength=len(stats))
        if previous is not None:
            earlier, counts = previous
            # As the threshold increases, each surviving region has one parent.
            parents = np.zeros(len(stats), int)
            ids = labels > 0
            parents[labels[ids]] = earlier[ids]
            stability = sizes / np.maximum(counts[parents], 1)
            match = 2 * hits / (sizes + area)
            for i in np.flatnonzero((parents > 0) & (hits > 0) & (stability > 0.5)):
                yield float(stability[i]), float(match[i]), labels == i
        previous = labels, sizes


def candidates(image, mask, thresholds):
    out = {}
    options = list(regions(image, mask, thresholds))
    if not options:
        return out
    for power in (1, 2):
        stability, match, part = max(options, key=lambda x: x[0] ** power * x[1])
        out[str(power)] = (stability, match, part)
    return out
