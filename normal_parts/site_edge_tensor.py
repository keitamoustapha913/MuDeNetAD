"""Learn directional variation across the entire support of repeated items."""

import cv2 as cv
import numpy as np

from . import site_gap_context as gaps
from . import site_set_completion as sets
from .data import load_normals, read

POLICIES = ("flow_first", "global_limit", "local_limit")


def tensor(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    dx, dy = [cv.Sobel(gray, -1, x, 1 - x, scale=0.125) for x in (1, 0)]
    return np.dstack(
        [cv.blur(f, (7, 7))[::2, ::2] for f in (dx * dx, dy * dy, dx * dy)]
    )


def precision(train):
    # Invert the local second moment, with a noise floor in flat areas.
    total = tensor(train[0]).astype("d")
    for image in train[1:]:
        total += tensor(image)
    a, b, c = cv.split((total / len(train)).astype("f"))
    a += 1
    b += 1
    return np.dstack([b, a, -2 * c]) / (a * b - c * c)[..., None]


def score(image, reference):
    return (tensor(image) * reference).sum(2)


def limits(values):
    # Each half estimates location-dependent variation. The other half
    # calibrates the maximum over a whole image. Require both to agree.
    bounds = []
    for j in (0, 1):
        scale = cv.dilate(values[j::2].max(0), np.ones((3, 3), "B")) + 5
        bounds.append(scale * (values[1 - j :: 2] / scale).max())
    return values.max(), np.maximum(*bounds)


def outline(field, shape):
    if field.max() <= 1:
        return None
    full = cv.resize(field, shape[::-1])
    _, labels = cv.connectedComponents((full > 0.01 * full.max()).astype("B"))
    return labels == labels.flat[full.argmax()]


def inspect(root, paths, areas):
    train = load_normals(root / "train/good")
    group = sets.discover(train)
    if group is None or next(iter(gaps.regions(train, group)), None) is None:
        return
    val = load_normals(root / "validation/good")
    if len(val) < 2:
        return
    ref = precision(train)
    ceilings = limits(np.stack([score(im, ref) for im in val]))
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        image = read(path)
        field = score(image, ref)
        yield tuple(
            outline(field / np.maximum(limit, 1e-6), image.shape[:2])
            for limit in ceilings
        )
