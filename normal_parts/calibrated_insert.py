"""Choose a mask threshold by recovering generated inserts on normal validation images."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .slender_insert import Slender, slender
from .textured_insert import Insert, insert


def practice(images, generate, seed):
    rng = np.random.default_rng(seed)
    for image in images:
        n = 64
        y, x = rng.integers(np.array(image.shape[:2]) - n + 1)
        area = np.s_[y : y + n, x : x + n]
        altered = image.copy()
        altered[area], target = generate(image[area], rng)
        truth = np.zeros(image.shape[:2], bool)
        truth[area] = target > 0
        yield altered, truth


def calibrate(net, examples):
    levels = np.arange(-4, 4.5, 0.5)
    counts = np.zeros((len(levels), 3), np.int64)
    for image, truth in examples:
        raw = cv.resize(net.raw(image), image.shape[1::-1])
        # Count hits and predicted area at all thresholds with two histograms.
        bins = np.searchsorted(levels, raw)

        def above(data):
            return np.bincount(data.ravel(), minlength=len(levels) + 1)[::-1].cumsum()[
                ::-1
            ][1:]

        counts[:, 0] += truth.sum()
        counts[:, 1] += above(bins[truth])
        counts[:, 2] += above(bins)
    dice = 2 * counts[:, 1] / np.maximum(1, counts[:, 0] + counts[:, 2])
    return {"threshold": float(levels[dice.argmax()]), "practice": dice.tolist()}


class CalibratedInsert(Insert):
    @classmethod
    def learn(cls, train, val, seed, *, narrow=True):
        base = (Slender if narrow else Insert).learn(train, val, seed)
        selection = calibrate(
            base.net, practice(val, slender if narrow else insert, seed + 1)
        )
        return cls(base.net, {**base.limits, **selection})

    def masks(self, image):
        raw = self.net.raw(image)
        scores = cv.resize(raw, image.shape[1::-1])
        out = {}
        for name, threshold in (("chosen", self.limits["threshold"]), ("fixed", -2)):
            _, labels = cv.connectedComponents(np.uint8(scores > threshold))
            for n, high in zip((3, 7, 11), self.limits["high"], strict=True):
                seed = cv.resize(cv.blur(raw, (n, n)), image.shape[1::-1]) > max(
                    high, 0
                )
                if seed.any():
                    keep = np.unique(labels[seed])
                    out[f"{name}_{n}"] = np.isin(labels, keep[keep != 0])
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    model = CalibratedInsert.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
        narrow=not args.wide,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
