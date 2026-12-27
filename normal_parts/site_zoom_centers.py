"""Measure validation center drift relative to the original image, in original pixels."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .peak_set import choose
from .site_route import peaks_at
from .site_set import correspond
from .site_zoom import bank, propose, refine
from .site_zoom_check import resize


def errors(points, resized, factor):
    restored = (resized + 0.5) / factor - 0.5
    match = np.stack([correspond(a, b) for a, b in zip(points, restored, strict=True)])
    return np.linalg.norm(match - points, axis=-1)


def check(root):
    train = [read(p) for p in sorted((root / "train/good").glob("*.png"))[::6]]
    val = load_normals(root / "validation/good")
    native = bank(train)
    ref = refine(train, native, propose(native))
    if ref is None:
        return
    points = peaks_at(val, ref.radius, ref.count)[:, :, 1:]
    for f in (0.8, 1.25, 0.9, 1.1):
        sample = resize(train, f)
        rows = bank(sample)
        photos = resize(val, f)
        old = choose(rows[:, ::2])
        for method, p in [
            ("ratio", old if old.separation > 1 else None),
            ("network", propose(rows)),
            ("refined", refine(sample, rows, propose(rows))),
        ]:
            if p is None or p.count != ref.count:
                print(root.name, f, method, "different count", flush=True)
                continue
            current = peaks_at(photos, p.radius, p.count)[:, :, 1:]
            drift = errors(points, current, f)
            print(
                root.name,
                f,
                method,
                p.radius,
                drift.size,
                np.round(
                    [
                        np.median(drift),
                        np.mean(drift),
                        np.percentile(drift, 90),
                        drift.max(),
                    ],
                    3,
                ),
                int((drift > ref.radius).sum()),
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        check(Path(p))
