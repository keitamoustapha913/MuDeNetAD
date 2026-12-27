"""Measure validation center consistency after resize and camera motion."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_pose import Pose, fit
from .site_pose_check import locations, transform
from .site_route import discover_route, peaks_at
from .site_set import site_centers
from .site_zoom import discover_scale
from .site_zoom_centers import errors
from .site_zoom_check import resize


def summarize(e):
    return [round(float(x), 3) for x in (e.mean(), np.quantile(e, 0.9), e.max())]


def measure(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    mode, pop, c = discover_route(train, val)
    if mode != "stationary":
        return
    base = {}
    k = pop.count
    for f in (1.0, 0.8, 0.9, 1.1, 1.25):
        sample = resize(train, f)
        ok, p = discover_scale(sample)
        if not ok or k != p.count:
            raise ValueError("Different population")
        rows = peaks_at(sample, p.radius, k)
        centers = site_centers(rows[:, :, 1:])
        if f == 1 and not np.array_equal(c, centers):
            raise ValueError("Different sites")
        ims = resize(val, f)
        rng = np.random.default_rng(16)
        edited, mats = zip(*(transform(im, rng, f) for im in ims), strict=True)
        a, b = [peaks_at(x, p.radius, k) for x in (ims, edited)]
        mats = np.stack(mats)
        for seed in (42, 7):
            pose = Pose(centers, p.radius, *fit(centers, rows, seed))
            for method in ("raw", "uniform", "lmeds", "learned"):
                x, y = [
                    d[:, :, 1:] if method == "raw" else locations(pose, d, method)
                    for d in (a, b)
                ]
                key = (seed, method)
                if f == 1:
                    base[key] = x
                scaled = errors(base[key], x, f)
                predicted = x @ mats[:, :, :2].transpose(0, 2, 1) + mats[:, None, :, 2]
                moved = errors(predicted, y, 1.0) / f
                print(f, seed, method, summarize(scaled), summarize(moved), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    measure(Path(sys.argv[1]))
