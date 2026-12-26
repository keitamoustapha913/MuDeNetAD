"""Check whether an opening classifier can distinguish empty space from a dark insert."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .enclosed_space import learn, spaces
from .opening_scan import discover


def probes(val, seed=42):
    rng = np.random.default_rng(seed)
    for i, _, area, part, (x, y) in discover(val) or []:
        h, w = part.shape
        pad = int(np.ceil(2 * np.sqrt(area)))
        if min(x, y) < pad or x + w + pad > val.shape[2] or y + h + pad > val.shape[1]:
            continue
        tile = val[i, y - pad : y + h + pad, x - pad : x + w + pad]
        opening = np.zeros(tile.shape[:2], np.uint8)
        opening[pad : pad + h, pad : pad + w] = part
        radius = int(np.ceil(0.3 * np.sqrt(area)))
        prior = (
            cv.dilate(
                opening,
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
            )
            > 0
        )
        mask = opening > 0
        # Simulate material filling the opening. Vary texture while preserving mean color.
        patch = val[rng.integers(len(val))]
        a, b = rng.integers(np.array(patch.shape[:2]) - np.array([h, w]) + 1)
        colors = patch[a : a + h, b : b + w][part > 0].astype("f")
        colors -= colors.mean(0)
        edited = tile.copy()
        edited[mask] = np.uint8((tile[mask].mean(0) + colors).clip(0, 255))
        yield tile, edited, prior, mask


def check(net, val):
    counts = {s: np.zeros(6, dtype=np.int64) for s in (0.5, 1.0, 1.5, 2.0)}
    for clean, edited, warning, opening in probes(val):
        for j, tile in enumerate((clean, edited)):
            for scale, stats in counts.items():
                stats[3 * j] += 1
                stats[3 * j + 1] += opening.sum()
            for scale, p, rim, mask in spaces(net, tile, warning):
                if p > 0.5 and rim > 0.95:
                    counts[scale][3 * j + 2] += (mask & opening).sum()
    return {s: a.tolist() for s, a in counts.items()}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for seed in (42, 7, 13, 31):
        print(json.dumps([seed, check(learn(train, seed), val)]), flush=True)
