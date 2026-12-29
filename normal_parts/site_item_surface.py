"""Look for local damage in a region learned from recurring individual items."""

import cv2 as cv
import numpy as np

from . import blemish

METHODS = ("boundary_support", "region_peak", "item_surface")


def responses(field, centers, radius):
    # Use the same inner fraction as the item identity classifier.
    inside = np.zeros(field.shape, "B")
    for center in centers:
        cv.circle(
            inside, tuple(np.rint(center[:2]).astype(int)), round(7 * radius / 8), 1, -1
        )
    smooth = cv.blur(field, (15, 15))
    return smooth, np.where(inside, smooth, -np.inf)


def measure(net, crowd, image):
    field = blemish.field(net, crowd.part, image)
    centers = np.column_stack(crowd.detector.locate(image))[:-1]
    return field, responses(field, centers, crowd.radius)


def review(net, crowd, val, test, rows, truth):
    limits = blemish.limits_from(
        [blemish.peaks(measure(net, crowd, im)[1]) for im in val]
    )
    result = {key: list(rows) for key in METHODS}
    for i, (image, row) in enumerate(zip(test, rows, strict=True)):
        if row[2]:
            continue
        field, layers = measure(net, crowd, image)
        for key, layer, limit in zip(METHODS[1:], layers, limits, strict=True):
            if layer.max() <= limit:
                continue
            mask = blemish.outline(cv.blur(field, (5, 5)), layer.argmax(), 0)
            if mask.any():
                overlap = (mask & truth(i)).sum()
                result[key][i] = (*row[:2], mask.sum(), row[3], overlap)
    return result


def extend(root, previous, mixtures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: dict.fromkeys(METHODS, v["boundary_support"]) for s, v in previous.items()
    }
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    shape = train[0].shape[:2]

    def truth(i):
        path = paths[i]
        if path.parent.name == "good":
            return np.zeros(shape, bool)
        return load_mask(root, path.parent.name, path, shape)

    for seed, mix in mixtures.items():
        part = mix.crowd.part
        net = blemish.learn(train, part, seed)
        result[seed] = review(
            net,
            mix.crowd,
            val,
            map(read, paths),
            previous[seed]["boundary_support"],
            truth,
        )
    return result
