"""Measure bend recognition after learning the direction of aligned bodies."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_bend import BendReview, patches, ridge, scores
from context_cells import collect, discover, restore
from context_cells_check import annotations, measure
from context_completion import support
from context_curve import predict
from context_direction import bodies, fit, orient
from context_tail import extension
from normal_parts.data import read


def evaluate(views, layout, shape, seed, curve=False):
    region = extension(views[0][0], layout[1])
    direction = fit(bodies(views[0][0], region), seed)
    data = [orient(direction, *view, region) for view in views]
    cutoff = support(views[0][0], layout[1])[2]
    (bank, rows), (held, _), (test, _) = [patches(x[0], region) for x in data]
    review = BendReview(bank, held, region, rows, shape, cutoff, seed)
    a, b = review.limits
    raw = scores(review.raw, test) > a
    high = scores(review.high, ridge(test)) > b
    if curve:
        maps = []
        for flags in (raw, raw & high):
            maps.extend(predict(test, data[2][1], flags, region, rows, shape))
        return [v[2] for v in data], review.limits, maps
    mask, _, cols = region
    results = [{} for _ in range(4)]
    for i in np.flatnonzero(raw | high):
        frame, cell, matrix = data[2][1][i]
        observed = np.zeros_like(mask)
        observed[rows, cols] = test[i].numpy() * 64 + 32 > cutoff
        joined = observed | mask
        _, labels = cv.connectedComponents(joined.astype("uint8"))
        near = np.isin(labels, np.unique(labels[mask]))
        for output, keep, part in zip(
            results,
            [raw[i], high[i], raw[i] & high[i], raw[i] & high[i]],
            [joined, joined, joined, near],
            strict=True,
        ):
            if keep:
                output.setdefault(frame, np.zeros(shape, bool))
                output[frame] |= restore(shape, cell, matrix, part)
    return [v[2] for v in data], review.limits, results


def check(root, seed, curve=False):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    layout = discover(train)
    views = [collect(x, layout, True, True) for x in (train, valid, test)]
    counts, limits, masks = evaluate(views, layout, test.shape[1:3], seed, curve)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    truth = annotations(root, paths)
    return [root.name, seed, counts, limits, measure(masks, truth, keys)]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2]), "--curve" in sys.argv),
            allow_nan=False,
        )
    )
