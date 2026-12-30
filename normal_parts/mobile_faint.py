"""Find spatially coherent periodic texture away from bright surfaces."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_pitch import field
from .mobile_spectrum import discover as elongated
from .mobile_spectrum import margins
from .mobile_surround import accessible


def coherent(f, eligible):
    """Count adjacent windows agreeing on a frequency up to sign."""
    x, y, p, c = f.transpose(2, 0, 1)
    valid = eligible & (np.hypot(x, y) >= 6) & (c > 3.25) & (p > 150)
    best = 0, None, None
    for a, b in np.unique(f[valid, :2], axis=0):
        # Conjugate Fourier peaks can switch signs near the vertical axis.
        close = ((abs(x - a) <= 1) & (abs(y - b) <= 1)) | (
            (abs(x + a) <= 1) & (abs(y + b) <= 1)
        )
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            (valid & close).astype("B")
        )
        for k in np.unique(labels[valid & (x == a) & (y == b)]):
            size = int(stats[k, 4])
            if size > max(2, best[0]):
                best = size, labels == k, close
    return best


def inspect(im, margin):
    region = accessible(im, margin)
    f = field(im, region)
    inside = cv.erode(region.astype("B"), np.ones((51, 51), "B"))
    peak = cv.dilate(im, np.ones((33, 33), "B"))
    score, core, close = coherent(f, ((inside > 0) & (peak < 165))[16:-15:8, 16:-15:8])
    if not score:
        return 0, None
    # Follow the same frequency through changes of illumination.
    relaxed = close & (f[:, :, 2] > 100) & (f[:, :, 3] > 3)
    _, labels = cv.connectedComponents(relaxed.astype("B"))
    grown = labels == labels[core][0]

    def paint(grid):
        mask = np.zeros_like(im)
        mask[16:-15:8, 16:-15:8] = grid
        return (
            cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) > 0
        ) & region.astype(bool)

    return score, (paint(core), paint(grown))


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    spec = discover(np.stack([gray(p) for p in paths[:64]]))
    if spec[0] < 0.6:
        return None
    train = np.stack([gray(p) for p in paths])
    if elongated(train, spec) is None:
        return None

    def load(path):
        return cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)

    raw = [load(p) for p in paths]
    margin = margins(train, raw, spec, radius_scale=2)
    if margin is None:
        return None
    calibration = raw + [load(p) for p in sorted(root.glob("validation/good/*.png"))]
    limit = max(inspect(im, margin)[0] for im in calibration)
    records = {}
    for g in GROUPS:
        for path in sorted((root / "test" / g).glob("*.png")):
            im = load(path)
            score, masks = inspect(im, margin)
            if score <= limit:
                continue
            truth = (
                np.zeros_like(im, bool)
                if g == "good"
                else load_mask(root, g, path, im.shape)
            )
            records[g + "/" + path.stem] = [
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "images": records, "examples": len(calibration)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
