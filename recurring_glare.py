"""Measure how much of a bright horizontal streak disrupts row discovery."""

import itertools
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from normal_parts.live_grid import shrink
from recurring_axes import fit_axis, periodic_peaks, refine


def sample(folder):
    paths = sorted(folder.glob("*.png"))
    return np.stack(
        [shrink(read(paths[i])) for i in np.linspace(0, len(paths) - 1, 16, dtype=int)]
    )


def compare(train, valid):
    # Work in transposed images so horizontal lines have a column index.
    a, b = [v.swapaxes(1, 2) for v in (train, valid)]
    expected = periodic_peaks(a.mean(0).min(2).mean(0))
    if expected is None:
        raise ValueError("Need a reference row layout")
    models = {str(s): fit_axis(a, s) for s in (42, 7)}
    models.update({f"robust{s}": fit_axis(a, s, robust=True) for s in (42, 7)})
    result = {}
    for width in [1, 3]:
        for fraction in [0, 0.125, 0.25, 0.5, 1.0]:
            rows = []
            for l, r in itertools.pairwise(expected):
                test = b.copy()
                mid = (int(l) + int(r)) // 2
                n = round(test.shape[1] * fraction)
                start = (test.shape[1] - n) // 2
                test[:, start : start + n, mid - width // 2 : mid + width // 2 + 1] = (
                    255
                )
                mean = test.mean(0).min(2)
                profile = mean.mean(0)
                lower = np.quantile(mean, 0.25, axis=0)
                axes = {
                    "lower": periodic_peaks(lower),
                    "mean": periodic_peaks(profile),
                    "median": periodic_peaks(np.median(mean, axis=0)),
                }
                for name, predict in models.items():
                    axis = predict(test)
                    axes[name] = (
                        None
                        if axis is None
                        else refine(
                            lower if name.startswith("robust") else profile, axis
                        )
                    )
                rows.append(
                    {
                        k: bool(
                            v is not None
                            and len(v) == len(expected)
                            and np.all(abs(expected - v) <= 2)
                        )
                        for k, v in axes.items()
                    }
                )
            result[f"{width}/{fraction}"] = {
                k: sum(r[k] for r in rows) for k in rows[0]
            }
    return {
        "reference": expected.tolist(),
        "trials_per_setting": len(expected) - 1,
        "recovered": result,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            compare(sample(root / "train/good"), sample(root / "validation/good"))
        )
    )
