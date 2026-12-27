"""Rescan locally blurred healthy photographs to test count confirmation."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .peak_set import discover
from .site_recount import Recount
from .site_route import peaks_at
from .site_spacing import count


def blur(image, point, radius):
    """Defocus a patch with a soft transition at its edge."""
    x, y = point
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    alpha = (4 - np.hypot(xx - x, yy - y) / radius).clip(0, 1).astype("f")[:, :, None]
    smooth = cv.GaussianBlur(image.astype("f"), (0, 0), radius)
    return np.rint(image * (1 - alpha) + smooth * alpha).astype(image.dtype)


def check(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    pop = discover(train[::12])
    rows = peaks_at(train, pop.radius, 23)
    clean = peaks_at(val, pop.radius, 23)
    model = Recount.learn(rows)
    k = model.k
    if not k:
        return
    blurred = peaks_at(
        [blur(im, v[k - 1, 1:], pop.radius) for im, v in zip(val, clean, strict=True)],
        pop.radius,
        23,
    )
    for seed in (42, 7, 13, 31):
        model = Recount.learn(rows, seed)
        assert k == model.k and model.supports(clean)
        print(root.name, seed, flush=True)
        for fraction in (0.0, 0.2, 0.3, 1.0):
            trials = []
            for run in range(10 if 0 < fraction < 1 else 1):
                x = clean.copy()
                idx = np.random.default_rng(run).choice(
                    len(x), round(fraction * len(x)), replace=False
                )
                x[idx] = blurred[idx]
                size = (x[:, :, 0] > pop.cutoff).sum(1)
                gap = (-np.diff(x[:, :22, 0], axis=1)).argmax(1) + 1
                trials.append(
                    [
                        np.mean(size == k) > 0.5,
                        np.mean(gap == k) > 0.5,
                        count(model.spacing, x[:, :21])[0] == k,
                        model.supports(x),
                    ]
                )
            print(fraction, np.sum(trials, axis=0), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        check(Path(p))
