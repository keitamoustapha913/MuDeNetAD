"""Check disjoint patch/context relationships on normal images and exchanges."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .context_views import ContextViews, collect
from .data import load_normals
from .landmark_targets import correspondence


def evaluate(images, points, radius, seed):
    centers = correspondence(points[0]).mean(0)
    (train, z), (val, a), (held, b) = [
        collect(ims, p, centers, radius) for ims, p in zip(images, points, strict=True)
    ]
    rng = np.random.default_rng(seed)
    results = {}
    for key, x, v, g, target in [
        ("original", train, val, held, z),
        ("shuffled", train, val, held, rng.permutation(z)),
        ("rotated", *(np.rot90(arr, axes=(2, 3)) for arr in (train, val, held)), z),
    ]:
        model = ContextViews.learn(centers, radius, x, target, v, a, seed)
        classes = model.classes(b)
        row = {"modes": len(model.modes), "validation": model.accuracy, "links": {}}
        for j, pred in model.predict(g).items():
            same = classes[:, None] == classes[None, :]
            np.fill_diagonal(same, False)
            different = classes[:, None] != classes[None, :]
            conflict = pred[:, None] != classes[None, :]
            row["links"][str(j)] = {
                "center": centers[j].tolist(),
                "errors": int((pred != classes).sum()),
                "n": len(pred),
                "same": [int((conflict & same).sum()), int(same.sum())],
                "different": [int((conflict & different).sum()), int(different.sum())],
            }
        results[key] = row
    return results


def check(root, seed):
    images = [
        load_normals(root / split / "good") for split in ("train", "validation", "test")
    ]
    detector = learn_landmarks(images[0], seed, refine=True)
    points = [
        np.stack([detector.locate(im)[0][: detector.count] for im in group])
        for group in images
    ]
    radius = round(getattr(detector, "radius", 3) * max(images[0].shape[1:3]) / 96)
    return evaluate(images, points, radius, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {
                root.name: {str(s): check(root, s) for s in (42, 7)}
                for root in args.roots
            },
            allow_nan=False,
        )
    )
