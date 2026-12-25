"""Stress-test missing-point prediction using only normal images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import pdist

from .area_landmarks import learn_landmarks
from .data import load_normals
from .layout_prediction import LayoutPrediction
from .relative_completion import compare


def evaluate(train, validation, good, seed):
    model = LayoutPrediction.fit(train, seed)
    spacing = np.median([pdist(row).min() for row in train])
    return {
        str(s): displace(model, train, validation, good, spacing, s)
        for s in (seed, 501, 502, 503)
    }


def displace(model, train, validation, good, spacing, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(len(validation), 1, 2)) * spacing
    g = rng.normal(size=(len(good), 1, 2)) * spacing
    return {
        str(p): compare(model, train, validation + v * (p / 100), good + g * (p / 100))
        for p in (0, 10, 20, 30, 40)
    }


def check(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)

    def points(images):
        return np.stack([model.locate(im)[0][: model.count] for im in images])

    return evaluate(
        points(train),
        points(load_normals(root / "validation/good")),
        points(load_normals(root / "test/good")),
        seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {
                root.name: {str(seed): check(root, seed) for seed in (42, 7)}
                for root in args.roots
            },
            allow_nan=False,
        )
    )
