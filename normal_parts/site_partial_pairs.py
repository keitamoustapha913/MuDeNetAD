"""Check unused foreground after two independent contour levels agree."""

import cv2 as cv
import numpy as np

from . import extent_sets
from . import site_contour_inventory as contours
from . import site_pair_accounting as accounting
from .data import load_normals, read
from .site_outer_match import reduced

POLICIES = ("extended", "two_levels", "boundary")


def measure(image, row, model):
    if row[model.count - 1, 0] <= model.cutoff:
        return None
    pair = contours.locate(extent_sets.proposals(image), model.sizes, min_levels=2)
    if pair is None:
        return None
    # Long folds at the enclosure border can also match an expected length.
    x, y = np.rint(pair.mean(1) / 2).astype(int).T
    if not model.roi[
        y.clip(0, model.roi.shape[0] - 1), x.clip(0, model.roi.shape[1] - 1)
    ].all():
        return None
    size, rest = accounting.remainder(
        model.net, image, model.roi, row[: model.count, 1:], pair, model.unit
    )
    return size, rest, pair


def limit(root, pattern, model):
    highest = 0
    for folder in ("train/good", "validation/good"):
        images = load_normals(root / folder)
        rows = accounting.compact.examples(
            [reduced(im) for im in images], pattern, model.count
        )[0]
        for im, row in zip(images, rows, strict=True):
            result = measure(im, row, model)
            if result is not None:
                highest = max(highest, result[0])
    return highest


def boundary(image, mask, unit):
    """Stop at the first half-height response rather than internal texture peaks."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    gradient = cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    depth = cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5)
    responses = []
    for offset in range(unit // 2):
        band = (abs(depth - offset - 1) <= 1) & mask
        if not band.any():
            break
        responses.append(gradient[band].mean())
    if not responses or max(responses) <= 0:
        return mask
    selected = int(np.argmax(np.array(responses) >= max(responses) / 2))
    return depth > selected


def predict(image, row, model, cutoff):
    result = measure(image, row, model)
    if result is None or result[0] <= cutoff:
        return None, None
    _, rest, pair = result
    mask = accounting.extra_masks(
        image.shape[:2], rest, pair, model.sizes, model.unit, False
    )[0]
    return mask, boundary(image, mask, model.unit)


def inspect(root, paths, areas, model, evidence):
    (pattern, *_), rows, _ = evidence
    cutoff = limit(root, pattern, model)
    if cutoff <= 0:
        return
    for path, area, row in zip(paths, areas, rows, strict=True):
        yield (None, None) if area else predict(read(path), row, model, cutoff)
