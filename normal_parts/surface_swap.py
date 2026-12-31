"""Swap a periodic pattern and noisy material to test the surface selector."""

import json

import cv2 as cv
import numpy as np
import torch

from .surface_choice import choose


def materials():
    shape = (40, 128, 128, 3)
    y, x = np.indices(shape[1:3])
    # Vary phase and brightness so both sampled pixel parities occur in each split.
    phase = np.arange(shape[0])[:, None, None]
    stripes = (x + y + phase) % 5 < 2
    pattern = np.broadcast_to(
        (60 + 135 * stripes + phase % 11)[..., None], shape
    ).astype("uint8")
    noisy = (
        np.random.default_rng(42).normal(128, 28, shape).clip(0, 255).astype("uint8")
    )
    return pattern, noisy


def experiment():
    pattern, noisy = materials()
    observations = {}
    for name, pair in (("original", (pattern, noisy)), ("swapped", (noisy, pattern))):
        images = np.concatenate(pair, axis=2)
        left = np.indices(images.shape[1:3])[1] < pattern.shape[2]
        regions = [left, ~left]
        detail = []
        for im in images:
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            d = cv.absdiff(gray, cv.blur(gray, (7, 7)))
            detail.append([float(d[r].mean()) for r in regions])
        runs = {}
        for seed in (42, 7):
            index, counts, _ = choose(images, regions, seed)
            runs[str(seed)] = {"counts": counts, "index": index}
        observations[name] = {"detail": np.mean(detail, 0).tolist(), "runs": runs}
    return observations


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(experiment()))
