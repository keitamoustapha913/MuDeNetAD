"""Audit relationship selection with fewer validation images, rotations and shuffles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist

from .area_landmarks import learn_landmarks
from .context_views import collect, features
from .data import load_normals
from .discovery import feature_modes
from .landmark_pair import ViewNet
from .landmark_targets import correspondence
from .link_evidence import evidence, held_out


def compare(train, context, val, validation_context, test, test_context, seed):
    labels = feature_modes(context, seed)
    modes = np.stack([context[labels == k].mean(0) for k in np.unique(labels)])
    result = {"classes": len(modes), "roles": []}
    if len(modes) < 2:
        return result
    expected = cdist(validation_context, modes).argmin(1)
    target = cdist(test_context, modes).argmin(1)
    x, v, g = map(features, [train, val, test])
    with torch.random.fork_rng(devices=[]):
        for j in range(x.shape[1]):
            logs = held_out(x[:, j], labels, seed)
            score = evidence(logs, len(modes))
            net = ViewNet.fit(x[:, j], labels, seed)
            correct = net.classify(v[:, j]) == expected
            pred = net.classify(g[:, j])
            # Circular contiguous windows give every validation image equal weight.
            offsets = np.arange(len(correct))[:, None]
            windows = {}
            for size in (8, 16, 32, len(correct)):
                ids = (offsets + np.arange(size)) % len(correct)
                covered = np.all(
                    [np.any(expected[ids] == k, axis=1) for k in range(len(modes))],
                    axis=0,
                )
                windows[str(size)] = int((covered & correct[ids].all(1)).sum())
            result["roles"].append(
                {
                    "log_ratio": score,
                    "direct": score > 0,
                    "validation_images": len(v),
                    "validation_errors": int((~correct).sum()),
                    "original_accepts": windows,
                    "test_images": len(g),
                    "test_errors": int((pred != target).sum()),
                }
            )
    return result


def evaluate(images, points, radius, seed):
    centers = correspondence(points[0]).mean(0)
    (x, z), (v, a), (g, b) = [
        collect(ims, p, centers, radius) for ims, p in zip(images, points, strict=True)
    ]
    return {
        "original": compare(x, z, v, a, g, b, seed),
        "rotated": compare(
            np.rot90(x, axes=(2, 3)),
            z,
            np.rot90(v, axes=(2, 3)),
            a,
            np.rot90(g, axes=(2, 3)),
            b,
            seed,
        ),
        "shuffled": compare(
            x, np.random.default_rng(seed).permutation(z), v, a, g, b, seed
        ),
    }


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
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
