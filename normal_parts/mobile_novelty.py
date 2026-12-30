"""Measure radial novelty relative to held-out normal candidates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_balance import band, radial_samples, ring
from .mobile_counts import GROUPS, gray
from .mobile_surround import accessible


def features(x):
    z = x.astype(float)
    return np.concatenate(
        [z.mean(-1), z.std(-1), abs(np.diff(z, axis=-2)).mean(-1)], -1
    )


def fit(train, valid, val, held):
    z = features(train)
    scale = np.maximum(1, z.std((0, 1)))
    ref = z / scale
    tree = cKDTree(ref.reshape(-1, ref.shape[-1]))

    def score(data):
        return tree.query(features(data) / scale, k=5)[0].mean(-1)

    # Omit the query itself when measuring normal training variation.
    dist = tree.query(ref, k=6)[0][..., 1:].mean(-1)
    limit = max(dist[valid].max(initial=0), score(val)[held].max(initial=0))
    return score, float(limit)


def collect(root):
    sampled = radial_samples(root, with_centers=True)
    if sampled is None:
        return None
    k, scale, margin, _, full, sample, (train_pts, train), (val_pts, val) = sampled
    radius = train.shape[-2] - 1
    bounds = band(train[:, :k].mean((0, 1, 3)))
    if not bounds or train.shape[0] * train.shape[1] < 6:
        return None

    def inside(im, pts):
        region = accessible(im, margin)
        r = int(np.ceil(radius / scale))
        interior = cv.erode(region.astype("B"), np.ones((2 * r + 1, 2 * r + 1), "B"))
        x, y = np.rint(2 * pts[:, :2] / scale).astype(int).T
        return interior[y, x] > 0

    def eligible(folder, pts):
        files = sorted(root.glob(folder + "/good/*.png"))
        return np.stack([inside(full(p), q) for p, q in zip(files, pts, strict=True)])

    valid = eligible("train", train_pts)
    held = eligible("validation", val_pts)
    if not valid.any() or not held.any():
        return None
    score, limit = fit(train, valid, val, held)
    records = {}
    for g in GROUPS:
        files = sorted((root / "test" / g).glob("*.png"))
        ims = [full(p) for p in files]
        pts, data = sample(map(gray, files), ims)
        for path, im, q, s in zip(files, ims, pts, score(data), strict=True):
            s = np.where(inside(im, q), s, 0)
            j = s.argmax()
            if s[j] <= limit:
                continue
            center = 2 * q[j, :2] / scale
            masks = [
                ring(im.shape, center, (0, r / scale))
                for r in (min(bounds[1], radius), radius)
            ]
            truth = (
                np.zeros_like(im, bool)
                if g == "good"
                else load_mask(root, g, path, im.shape)
            )
            records[g + "/" + path.stem] = [
                float(s[j]),
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "limit": limit,
        "images": records,
        "normal_band": bounds,
        "examples": int(valid.sum() + held.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
