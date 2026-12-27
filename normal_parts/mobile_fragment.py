"""Recover unfamiliar fragments using agreement between two neural views."""

import cv2 as cv
import numpy as np

from .mobile_copy import distances, embedding
from .mobile_extent import locate
from .mobile_residue import grow
from .mobile_texture import strongest
from .texture_residual import hull


def residual(model, im):
    _, neural, long, compact = model.fields(im)
    _, mask = strongest(neural & ~grow(long | compact, 15) & model.region)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    agreement = float((neural & long).sum() / max(1, long.sum()))
    x, y, spare = locate(model.detector, im)[-1]
    near = False
    if mask.any():
        i, j = np.where(mask)
        near = bool(np.min((j - x) ** 2 + (i - y) ** 2) < model.radius**2)
    return [
        int(mask.sum()),
        float(gray[mask].mean()) if mask.any() else 255.0,
        agreement,
        float(spare),
        near,
    ], mask


def connected(active, mask):
    if not mask.any():
        return np.zeros_like(mask)
    _, labels = cv.connectedComponents(np.uint8(grow(active | mask, 9)))
    return active & np.isin(labels, np.unique(labels[mask]))


def options(model, net, metric, levels, im, mask):
    f, v = embedding(model, net, im)
    field = distances(f, v, metric)
    result = {"raw": mask, "local": hull(mask), "padded": grow(mask, 7)}
    for name, threshold in zip(("broad", "narrow"), levels[:2], strict=True):
        active = (
            cv.resize(
                np.uint8(field > threshold),
                im.shape[1::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        region = connected(active, mask)
        result[name] = region
        result[name + "_hull"] = hull(region)
        result[name + "_pad"] = grow(region, 7)
    return result


def limits_from(cal, radius):
    significant = [row for row in cal if row[0] >= radius**2 / 2]
    if not significant:
        raise ValueError("No substantial normal residuals")
    return (
        radius**2 / 2,
        float(np.median([row[0] for row in significant])),
        min(row[1] for row in significant),
        float(np.median([row[2] for row in cal])),
        float(np.percentile([row[3] for row in cal], 95)),
    )


def choose(stats, limits, prior, mode="full"):
    area, brightness, agreement, score, near = stats
    minimum, typical, dark, usual, peak = limits
    if mode == "before" or area < minimum:
        return None
    if not prior and brightness < dark and agreement >= usual and mode != "spare":
        key = "broad_pad"
    elif near and score > peak and area < typical and mode != "dim":
        key = "padded" if prior and prior < 3 * area else "narrow"
    else:
        return None
    return mode if mode in ("raw", "padded", "broad", "narrow") else key


def predict(model, net, metric, levels, limits, im, prior):
    stats, mask = residual(model, im)
    key = choose(stats, limits, int(prior.sum()))
    if key is None:
        return prior
    candidate = options(model, net, metric, levels, im, mask)[key]
    return candidate if candidate.any() else prior
