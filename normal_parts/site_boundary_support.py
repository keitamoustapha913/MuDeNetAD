"""Limit edge spill near openings using evidence inside the fitted surface."""

import cv2 as cv
import numpy as np

from . import site_opening as opening

METHODS = ("anchors", "deep_support", "boundary_support")


def supported(mask, depth, scores, minimum):
    # Allow for the eight-pixel detection depth and two-pixel dilation on both axes.
    core = opening.close((scores > 2) & (depth >= minimum), 5)
    distance = cv.distanceTransform(1 - core, cv.DIST_L2, 5)
    return mask & ((depth >= 8) | (distance <= np.hypot(10, 10)))


def review(image, area, model):
    net, upper, limits, ragged = model
    for key, size, seed, depth, scores in opening.candidates(image, net, upper):
        if key != "fitted" or size <= limits[key]:
            continue
        region = opening.outline(depth, scores, seed)
        grown = cv.dilate(region.astype("B"), np.ones((5, 5), "B")) > 0
        mask = ragged.predict(image, grown, 25)
        if mask.sum() == area:
            return {
                key: supported(mask, depth, scores, minimum)
                for key, minimum in zip(METHODS[1:], (8, 4), strict=True)
            }
    return {}


def extend(root, previous, models):
    from localization_metrics import load_mask

    from .data import read

    result = {s: {k: list(v["anchors"]) for k in METHODS} for s, v in previous.items()}
    paths = sorted(root.glob("test/*/*.png"))
    for s, model in models.items():
        for i, (path, row) in enumerate(zip(paths, result[s]["anchors"], strict=True)):
            if not row[2]:
                continue
            image = read(path)
            masks = review(image, row[2], model)
            if not masks:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in masks.items():
                result[s][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
