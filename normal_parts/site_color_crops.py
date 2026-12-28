"""Probe frozen predictors across collections without tracks or product geometry."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_color_transfer import RAW, fit, samples
from .site_pallor import features


def crops(images, seed):
    # Find a colorful interior by the same rule for all collections.
    rng = np.random.default_rng(seed)
    for image in images:
        h, w = image.shape[:2]
        points = rng.integers([h - 63, w - 63], size=(8, 2))
        patches = [image[y : y + 64, x : x + 64] for y, x in points]
        yield max(patches, key=lambda a: np.ptp(a[28:36, 28:36], axis=2).mean())


def edit(patch, amount):
    rows, cols = np.ogrid[:64, :64]
    mask = (rows - 32) ** 2 + (cols - 32) ** 2 <= 16
    changed = patch.copy()
    pixels = patch[mask].astype("f")
    changed[mask] = np.rint(pixels + amount * (pixels.mean(1, keepdims=True) - pixels))
    return changed, mask & (changed != patch).any(2)


@torch.no_grad()
def scores(patch, networks):
    x, y = features(patch)
    inp = torch.from_numpy(x)
    predictions = [x[..., 0], *(net(inp)[..., 0].numpy() for net in networks)]
    return (np.stack(predictions) - y)[:, 10:-10, 10:-10]


def check(val, test, networks, amount):
    peaks = np.array([scores(p, networks).max((1, 2)) for p in val])
    limits = np.quantile(peaks, 0.95, axis=0)
    alarms, dice = [], []
    for patch in test:
        alarms.append(scores(patch, networks).max((1, 2)) > limits)
        altered, truth = edit(patch, amount)
        if not truth.any():
            continue
        target = truth[10:-10, 10:-10]
        pred = scores(altered, networks) > limits[:, None, None]
        dice.append(2 * (pred & target).sum((1, 2)) / (pred.sum((1, 2)) + target.sum()))
    if not dice:
        raise ValueError("No visible edits")
    return np.sum(alarms, 0), np.array(dice)


def run(roots, sources):
    data = np.vstack([samples(load_normals(r / "train/good")) for r in sources])
    models = {s: [fit(data, s, mode)[1] for mode in RAW] for s in (42, 7)}
    print("order", "direct", *RAW)
    for root in roots:
        val, test = [
            [p.copy() for p in crops(load_normals(root / split / "good"), seed)]
            for split, seed in (("validation", 23), ("test", 37))
        ]
        for s, nets in models.items():
            for amount in (0.5, 1.0):
                alarms, dice = check(val, test, nets, amount)
                print(
                    root.name,
                    s,
                    amount,
                    len(test),
                    len(dice),
                    alarms,
                    (dice > 0).sum(0),
                    (dice.mean(0) * 100).round(2),
                    flush=True,
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=5)
    parser.add_argument("--sources", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    run(args.roots, args.sources)
