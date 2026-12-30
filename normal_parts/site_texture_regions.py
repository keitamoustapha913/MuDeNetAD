"""Refine recurring colored regions by learning their local texture identities."""

import cv2 as cv
import numpy as np

from . import materials, site_material_interleaving

POLICIES = ("mixture", "minimum_fill", "margin_fill", "minimum_first", "margin_first")


def patches(image):
    color = image.astype("f") / 255
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    bands = [abs(gray - cv.blur(gray, (k, k))) for k in (3, 5, 9)]
    raw = np.dstack([color, *bands])
    return np.concatenate([cv.blur(raw, (k, k))[1::2, 1::2] for k in (5, 11)], axis=2)


def discover(train, *, subdivide=True):
    saturation = np.stack([materials.saturation(im) for im in train])
    level = cv.threshold(saturation[::6].reshape(-1, 1), 0, 255, cv.THRESH_OTSU)[0]
    frequency = cv.resize(
        (saturation > level).mean(0), (64, 64), interpolation=cv.INTER_AREA
    )
    cutoff = cv.threshold(np.uint8(frequency * 255), 0, 255, cv.THRESH_OTSU)[0]
    count, labels = cv.connectedComponents(np.uint8(frequency > cutoff / 255))
    cells = [labels == i for i in range(1, count) if (labels == i).mean() > 0.05]
    if not cells:
        return None
    if not subdivide:
        return np.stack(cells) if len(cells) > 1 else None
    mean = np.stack([patches(im) for im in train[::4]]).mean(0)
    # The existing split routine measures change in the fourth feature.
    mean[:, :, 3] /= mean[:, :, 3].std().clip(0.001)
    regions = []
    for cell in cells:
        pieces = materials.split(cell, mean)
        regions.extend(
            pieces if min(p.sum() for p in pieces) > 0.2 * cell.sum() else [cell]
        )
    return np.stack(regions) if len(regions) > 1 else None


def predict(regions, healthy, test):
    """Require every learned class to dominate its region in every healthy photo."""

    def confidence(batch):
        return np.stack(
            [batch[..., i][:, area].mean(1) for i, area in enumerate(regions)], 1
        )

    minimum = confidence(healthy).min(0)
    if np.any(minimum <= 0.5):
        return np.zeros((len(test), 2, 128, 128), bool)
    thresholds = np.stack([minimum, 0.9 * minimum])
    alerts = confidence(test)[:, None, :] < thresholds
    masks = (alerts[..., None, None] & regions).any(2)
    return masks.repeat(2, 2).repeat(2, 3)


def compare(train, val, test, seed, *, subdivide=True):
    regions = discover(train, subdivide=subdivide)
    empty = np.zeros((len(test), 2, 128, 128), bool)
    if regions is None:
        return empty
    data = tuple(
        np.stack([patches(im) for im in batch]) for batch in (train, val, test)
    )
    result = site_material_interleaving.classify(
        data, regions, seed, include_train=True
    )
    if result is None:
        return empty
    calibration, observed, fit = result
    return predict(regions, np.concatenate([fit, calibration]), observed)
