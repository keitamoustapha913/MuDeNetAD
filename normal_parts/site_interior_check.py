"""Challenge the secondary contrast models with marks on healthy test images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_exposure
from .data import load_normals, read
from .site_interior import Interior, centers


def probe(model, images):
    rng = np.random.default_rng(59)
    values = []
    for im in images:
        support = model.support
        locations = centers(im, support)
        if not locations:
            continue
        center = np.array(locations[rng.integers(len(locations))])
        angle = rng.uniform(0, 2 * np.pi)
        offset = np.rint(
            support.scale * 0.3 * np.array([np.cos(angle), np.sin(angle)])
        ).astype(int)
        altered = im.copy()
        truth = np.zeros(im.shape[:2], "uint8")
        results = []
        for point in (center + offset, center - offset):
            mark = np.zeros_like(truth)
            cv.circle(
                mark,
                tuple(point),
                round(support.scale * rng.uniform(0.06, 0.14)),
                1,
                -1,
            )
            truth |= mark
            altered[mark > 0] = im[mark > 0] * rng.uniform(0.1, 0.65)
            masks = model.options(altered, np.zeros_like(truth, bool))
            results.append(
                [2 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
            )
        values.append(results)
    return np.asarray(values).reshape(-1, 2, len(model.names))


def counts(images, support, fill):
    return np.bincount([len(centers(im, support, fill)) for im in images])


def check(root, seed):
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    support = site_exposure.discover(
        site_exposure.fit(site_exposure.downsample(train), seed), train
    )
    model = Interior.learn(support, train, val, seed)
    if model is None:
        print(root.name, seed, "no model")
        return
    print(root.name, seed, "validation RMSE", model.validation_rmse)
    for fill in (False, True):
        print(
            "filled",
            fill,
            "count frequencies",
            counts(train, support, fill),
            counts(val, support, fill),
        )
    paths = sorted((root / "test/good").glob("*.png"))
    values = probe(model, (read(p) for p in paths))
    if len(values):
        print(
            "eligible",
            len(values),
            "of",
            len(paths),
            "hits",
            (values > 0).sum(0),
            "mean Dice",
            values.mean(0),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for path in parser.parse_args().roots:
        for start in (42, 7):
            check(path, start)
