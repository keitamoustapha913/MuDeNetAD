"""Measure reachable missed pixels on verified predictions. Diagnostic use only."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from completion_net import window
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score, unpack


def analyze(prior, truth):
    n, h, a = score(prior, truth)
    if n == 0:
        raise ValueError("Expected physical damage")
    missing = truth & ~prior
    bins = np.zeros(6, dtype=np.int64)
    if not a:
        bins[-1] = n
        return bins, np.zeros(7)
    dist = cv.distanceTransform((~prior).astype("B"), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    bins[:5] = np.bincount(np.searchsorted([1, 3, 8, 16], dist[missing]), minlength=5)
    _, labels = cv.connectedComponents(truth.astype("B"))
    connected = truth & np.isin(labels, np.unique(labels[prior]))
    crop = np.zeros_like(prior)
    region = window(prior)
    if region is not None:
        crop[region[0]] = True

    def gain(extra):
        return 200 * (h + extra) / (n + a + extra) - 200 * h / (n + a)

    sizes = [
        *np.cumsum(bins[:4]),
        np.count_nonzero(missing & connected),
        np.count_nonzero(missing & crop),
        n - h,
    ]
    return bins, np.array([gain(k) for k in sizes])


def measure(root, archive):
    with lzma.open(archive, "rb") as stream:
        product, seed, keys = json.loads(stream.readline())
        expected = {
            k: list(map(int, (n, h, a)))
            for p, k, n, _, _, h, a in map(
                str.split, Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
            )
            if p == product
        }
        if (
            root.name != product
            or set(keys) != set(expected)
            or len(keys) != len(expected)
        ):
            raise ValueError("Unpaired inputs")
        totals = []
        for key in keys:
            path = root / "test" / (key + ".png")
            shape = read(path).shape[:2]
            mask = unpack(stream.read((int(np.prod(shape)) + 7) // 8), shape)
            if path.parent.name != "structural_anomalies":
                continue
            truth = load_mask(root, path.parent.name, path, shape)
            if score(mask, truth) != expected[key]:
                raise ValueError("Changed prior")
            totals.append(analyze(mask, truth))
        if stream.read(1):
            raise ValueError("Trailing masks")
    bins, gains = map(np.stack, zip(*totals, strict=True))
    return [
        product,
        seed,
        len(totals),
        bins.sum(0).tolist(),
        gains.mean(0).round(5).tolist(),
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    print(json.dumps(measure(*map(Path, sys.argv[1:])), allow_nan=False))
