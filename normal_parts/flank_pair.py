"""Subtract recurring normal responses and check independent proposed regions."""

import cv2 as cv
import numpy as np

from .flank import features, limits, proposal


class Adjusted:
    def __init__(self, net, images):
        self.net = net
        window = np.ones((7, 7), "uint8")
        maps = [cv.dilate(net.raw(features(im)), window) for im in images]
        self.normal = np.quantile(maps, 0.95, axis=0).astype("f").clip(0)

    def raw(self, x):
        return self.net.raw(x) - self.normal


def calibrate(models, images):
    return [
        limits(stats)
        for stats in zip(
            *[[proposal(m, im)[0] for m in models] for im in images], strict=True
        )
    ]


def candidates(models, im, cuts):
    masks = []
    ratios = []
    for net, cut in zip(models, cuts, strict=True):
        stats, mask = proposal(net, im)
        masks.append(mask)
        ratios.append(float(stats[0] / max(1e-6, cut[0])))
    a, b = masks
    return ratios, a | b, a & b


def accepts(ratios, intersection, area, mode="both"):
    if area or not intersection:
        return False
    if mode == "both":
        return min(ratios) > 1
    if mode == "either":
        return max(ratios) > 1
    if mode == "geometric":
        return ratios[0] * ratios[1] > 1
    raise ValueError(mode)


def predict(models, cuts, image, prior):
    """Preserve existing predictions and fill empty masks only on agreement."""
    if prior.any():
        return prior
    ratios, union, common = candidates(models, image, cuts)
    return union if accepts(ratios, common.any(), 0) else prior
