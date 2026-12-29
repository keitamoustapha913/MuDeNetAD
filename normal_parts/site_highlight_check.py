"""Compare learned and direct warnings on artificial edits of healthy photos."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_exposure import discover, downsample, fit
from .site_highlight import Highlight, tiles
from .site_shine import peak


def edit(image, point, rng):
    """Add a centered curved highlight, tapering to zero at the crop boundary."""
    y, x = point
    out = image.copy()
    patch = out[y - 16 : y + 17, x - 16 : x + 17]
    i, j = np.mgrid[-16:17, -16:17]
    angle = rng.uniform(0, np.pi)
    d = i * np.cos(angle) + j * np.sin(angle)
    u = j * np.cos(angle) - i * np.sin(angle)
    strength = rng.uniform(6, 35)
    z = (d - rng.uniform(-0.035, 0.035) * u**2) / rng.uniform(0.5, 3)
    delta = strength * np.exp(-0.5 * (z**2 + (u / rng.uniform(5, 12)) ** 2))
    taper = np.clip((16 - np.hypot(i, j)) / 5, 0, 1)
    patch[:] = np.rint(patch + (delta * taper)[:, :, None]).clip(0, 255)
    return out


def evaluate(validation, support, model, direct_limit, seed):
    rng = np.random.default_rng(seed)
    counts = {
        "eligible": 0,
        "direct": 0,
        "direct_near": 0,
        "learned": 0,
        "learned_near": 0,
    }
    for image in validation:
        _, points = tiles(image, support)
        if not len(points):
            continue
        center = points[rng.integers(len(points))]
        changed = edit(image, center, rng)
        if np.array_equal(image, changed):
            continue
        counts["eligible"] += 1
        for name, measure, limit in (
            ("direct", peak, direct_limit),
            ("learned", model.peak, model.limit),
        ):
            value, point = measure(changed, support)
            if point is not None and value > limit:
                counts[name] += 1
                counts[name + "_near"] += int(np.linalg.norm(center - point) <= 16)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    for seed in (42, 7):
        support = discover(fit(downsample(train), seed), train)
        if support is None:
            print(seed, "no surface")
            continue
        model = Highlight.learn(train, validation, support, seed)
        if model is None:
            print(seed, "insufficient patches")
            continue
        limit = max(
            peak(im, support)[0] for group in (train, validation) for im in group
        )
        for offset in (2000, 3000):
            print(
                seed, offset, evaluate(validation, support, model, limit, seed + offset)
            )


if __name__ == "__main__":
    main()
