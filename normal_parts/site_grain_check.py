"""Measure fine texture localization with fixed and learned pixel predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .data import load_normals
from .site_grain import Grain, calibrate, views
from .site_roughness_check import challenge


def evaluate(model, images):
    print(model.names)
    for smooth in (False, True):
        for size in (0.125, 0.25):
            scores = challenge(model, images, size, smooth)
            print(
                smooth,
                size,
                len(scores),
                (scores > 0).sum(0),
                scores.mean(0) if len(scores) else None,
            )


def errors(samples, learned):
    """Mean absolute error on held-out pixels with no padding or center input."""
    neighbors = np.float32([[0, -0.25, 0], [-0.25, 1, -0.25], [0, -0.25, 0]])
    g = cv.getGaussianKernel(5, 1, cv.CV_32F)
    gaussian = g @ g.T
    gaussian[2, 2] = 0
    gaussian /= -gaussian.sum()
    gaussian[2, 2] = 1
    return np.mean(
        [
            [
                np.abs(cv.filter2D(im, cv.CV_32F, k))[2:-2, 2:-2].mean()
                for k in (neighbors, gaussian, learned)
            ]
            for im in samples
        ],
        axis=0,
    )


class Cascade:
    names = ("original", "agreement", "fallback")

    def __init__(self, original, grain):
        self.original = original
        self.grain = grain
        self.support = grain.support

    def options(self, image, prior):
        from .site_interior import crops

        components = list(crops(image, self.support))
        first = self.original.inspect(components, prior)[-1]
        second = self.grain.inspect(components, prior)[-1]
        return [first, second, first if first.any() else second]


def check(root, seed):
    train, val, test = [
        load_normals(root / g / "good") for g in ("train", "validation", "test")
    ]
    support = site_exposure.learn(train, val, seed)
    if support is None:
        return
    a, b = views(train, support), views(val, support)
    grain = Grain.fit(support, a, b, seed)
    if grain is None:
        return
    print(seed, len(a), len(b))
    print("Center errors", errors(b, grain.narrow.kernel))
    for w in (5, 9, 13, 17):
        model = calibrate(support, a, b, seed, w, None)
        print("Gaussian", w)
        evaluate(model, test)
    evaluate(grain, test)
    evaluate(Cascade(model, grain), test)
    counts = np.zeros(len(grain.names), int)
    for image in test:
        masks = grain.options(image, np.zeros(image.shape[:2], bool))
        counts += [mask.any() for mask in masks]
    print("Healthy alarms", counts)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for seed in (42, 7):
        check(root, seed)
