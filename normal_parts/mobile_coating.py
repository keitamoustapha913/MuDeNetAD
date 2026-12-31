"""Look for excess color coverage across multiple brightness levels on aligned parts."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_chroma import complete, train_completion
from .mobile_counts import GROUPS, gray, read
from .mobile_surround import fit_geometry, match

ORDERS = tuple(permutations(range(3)))
CUTS = (90, 120, 150, 180, 210, 230)


def transform(p, d, w):
    v = np.array([-d[1], d[0]])
    return np.column_stack([d, v, p - (w + 25) * d - 27 * v]).astype("d")


def strip(im, p, d, w):
    # The full length is twice the measured half-resolution length.
    grid = (
        p
        + np.arange(-w - 25, w + 26)[:, None] * d
        + np.arange(-27, 28)[:, None, None] * np.array([-d[1], d[0]])
    )
    return cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)


def reference(paths, pairs, lengths, load=read):
    samples = []
    for i, parts in pairs.items():
        im = load(paths[i])
        for (x, y, _, _, angle), w in zip(parts, lengths, strict=True):
            d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            samples.append(strip(im, np.array([2 * x, 2 * y]), d, w))
    return samples


def material(x, order):
    hi, mid, lo = order
    return (x[..., hi] > x[..., mid] + 2) & (x[..., mid] > x[..., lo] + 2)


def coverage(z):
    x = z[15:40].astype("f")
    light = x.mean(-1)
    result = []
    for order in ORDERS:
        selected = material(x, order)
        channels = np.stack([selected & (light > cut) for cut in CUTS], -1)
        result.append(cv.blur(channels.astype("f"), (25, 15))[7:18, 36:-36].max((0, 1)))
    return np.stack(result)


def strongest(values, ref):
    # Use the third strongest exceedance for a single color order.
    ratios = (values + 0.02) / (ref + 0.02)
    scores = np.sort(ratios, axis=1)[:, -3]
    j = scores.argmax()
    return float(scores[j]), ORDERS[j]


def masks(z, order, nets):
    x = z.astype("f")
    votes = material(x, order) & (x.mean(-1) > CUTS[2])
    grown = cv.blur(votes.astype("f"), (7, 7)) > 0.2
    return [votes, *[complete(z, votes, net) for net in nets], grown]


def collect(root):
    fit = fit_geometry(root, radius_scale=2)
    if fit is None:
        return None
    level, lengths, pairs, margin, _, locate, ts, _, _ = fit
    samples = reference(sorted(root.glob("train/good/*.png")), pairs, lengths)
    ref = np.maximum.reduce([coverage(z) for z in samples])
    # Two equal-sized views per strip allow one shared completion model.
    tiles = [a for z in samples for a in (z[:, :65], z[:, -65:])]
    nets = [train_completion(tiles, level, s) for s in (42, 7)]
    records = {}
    for g in ("val", *GROUPS):
        folder = root / ("validation/good" if g == "val" else "test/" + g)
        for path in sorted(folder.glob("*.png")):
            im = read(path)
            peaks = locate(gray(path))
            parts = match(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY), ts, level, peaks, margin, lengths
            )
            options = []
            for (_, p, d), w in zip(parts, lengths, strict=True):
                z = strip(im, p, d, w)
                values = coverage(z)
                if g == "val":
                    ref = np.maximum(ref, values)
                    continue
                score, order = strongest(values, ref)
                if score > 1.05:
                    options.append((score, order, z, transform(p, d, w)))
            if not options:
                continue
            score, order, z, matrix = max(options, key=lambda item: item[0])
            shape = im.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            estimates = []
            for m in masks(z, order, nets):
                pred = (
                    cv.warpAffine(
                        m.astype("B"), matrix, shape[::-1], flags=cv.INTER_NEAREST
                    )
                    > 0
                )
                estimates.append(count(pred, truth)[1:])
            records[g + "/" + path.stem] = [score, int(truth.sum()), estimates]
    return {"limit": 1.05, "samples": len(samples), "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
