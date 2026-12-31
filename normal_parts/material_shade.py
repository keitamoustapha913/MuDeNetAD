"""Learn the extent of connected dark material in recurring regions."""

import cv2 as cv
import numpy as np

from . import change_regions
from .surface_coherence import region


def outline(layers, part, *, single=False):
    """Keep connected proposals supported at neighboring brightness levels."""
    result = np.zeros_like(part, dtype="B")
    previous = None
    for marks in layers:
        if single:
            result |= marks
        elif previous is not None and (previous & marks).any():
            _, labels = cv.connectedComponents(marks.astype("B"))
            ids = np.unique(labels[previous & marks])
            keep = np.isin(labels, ids).astype("B")
            contours, _ = cv.findContours(
                keep, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            cv.drawContours(result, contours, -1, 1, -1)
        previous = marks
    return (result > 0) & part


def learn(train, valid, mask):
    crop = region(mask)
    part = mask[crop]

    def gray(im):
        return cv.cvtColor(im[crop], cv.COLOR_BGR2GRAY)

    histogram = np.zeros(256, "int64")
    for im in train:
        histogram += np.bincount(gray(im)[part], minlength=256)
    ranks = histogram.sum() * np.array([0.005, 0.01, 0.02, 0.05, 0.1])
    bounds = np.unique(np.searchsorted(histogram.cumsum(), ranks))
    if len(bounds) < 2:
        return None

    def components(im):
        a = gray(im)
        for limit in bounds:
            _, labels, stats, _ = cv.connectedComponentsWithStats(
                (part & (a <= limit)).astype("B")
            )
            yield labels, stats[:, cv.CC_STAT_AREA]

    caps = np.max(
        [
            [sizes[1:].max(initial=0) for _, sizes in components(im)]
            for collection in (train, valid)
            for im in collection
        ],
        axis=0,
    )

    def proposals(im):
        return [
            (labels > 0) & (sizes[labels] > cap)
            for (labels, sizes), cap in zip(components(im), caps, strict=True)
        ]

    return crop, part, proposals


def fit(train, valid, *, audit=False, areas=None):
    if min(len(train), len(valid)) < 5:
        return None
    if areas is None:
        areas = change_regions.stable(train)
    if len(areas) < 2:
        return None
    models = [
        model
        for mask in areas
        if mask.any() and (model := learn(train, valid, mask)) is not None
    ]
    if not models:
        return None

    def predict(im, prior):
        if prior.any():
            return (prior, prior) if audit else prior
        result = prior.copy()
        control = prior.copy() if audit else None
        for crop, part, proposals in models:
            layers = proposals(im)
            result[crop] |= outline(layers, part)
            if audit:
                control[crop] |= outline(layers, part, single=True)
        return (result, control) if audit else result

    return predict
