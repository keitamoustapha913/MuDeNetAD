"""Check whether completing simulated marks needs visual information."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from completion_check import synthetic
from completion_net import examples, proposals, train


def strokes(net, roots):
    results = {}
    for root in roots:
        rng = np.random.default_rng(931)
        rows = []
        for im in examples([root], "validation", 931, 20):
            # A bent line with one missing end. Neither shape nor crop size
            # matches the ellipses and half-plane cuts used in training.
            y = rng.integers(10, 30, 3)
            points = np.column_stack(([5, 20, 34], y)).astype("i")
            thickness = int(rng.integers(2, 7))
            target = np.zeros(im.shape[:2], "B")
            cv.polylines(target, [points], False, 1, thickness)
            prior = target.astype(bool)
            prior[:, rng.integers(17, 29) :] = False
            color = rng.uniform(0, 255, 3)
            alpha = rng.uniform(0.4, 1) * target[..., None]
            image = np.uint8(im * (1 - alpha) + color * alpha)
            outputs = {"prior": prior, **proposals(net, image, prior)}
            rows.append(
                [
                    200 * int((m & target).sum()) / (m.sum() + target.sum())
                    for m in outputs.values()
                ]
            )
        results[root.name] = np.mean(rows, axis=0).round(3).tolist()
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    patches = examples(roots, "train", seed, 64)
    for blind in [True, False]:
        net = train(patches, seed, geometry_only=blind)
        data = {root.name: synthetic(net, root) for root in roots}
        print(
            json.dumps([seed, blind, data, strokes(net, roots)], allow_nan=False),
            flush=True,
        )
