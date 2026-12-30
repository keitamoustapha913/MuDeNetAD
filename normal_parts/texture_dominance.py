"""Find unusual concentrations of a dominant color on textured material."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def measure(im):
    x = im.astype("f")
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    local = cv.blur(gray, (13, 13))
    contrast = np.sqrt(np.maximum(0, cv.blur(gray * gray, (13, 13)) - local * local))
    channels = cv.split(x)
    rows = []
    for j, u in enumerate(channels):
        other = np.maximum(channels[(j + 1) % 3], channels[(j + 2) % 3])
        field = np.maximum(0, u - other) * contrast
        score = cv.blur(field, (31, 31), borderType=cv.BORDER_CONSTANT)
        _, peak, _, center = cv.minMaxLoc(score)
        rows.append((peak, center, field))
    return rows


def outlines(row):
    peak, (x, y), field = row
    smooth = cv.blur(field, (5, 5))
    window = np.zeros_like(field, "B")
    cv.rectangle(window, (x - 24, y - 24), (x + 24, y + 24), 1, -1)

    def hull(fraction):
        mask = window & (smooth > peak * fraction)
        points = cv.findNonZero(mask)
        if points is not None:
            cv.fillConvexPoly(mask, cv.convexHull(points), 1)
        return mask > 0

    return hull(0.5), hull(0.1)


def interruption(im, channel, center, fallback):
    """Look for a local break only on a majority-color surface."""
    x, y = center
    patch = cv.getRectSubPix(im, (49, 49), center).astype("f")
    lead = patch[:, :, channel] - np.max(np.delete(patch, channel, axis=2), axis=2)
    material = lead > lead.max() * 0.5
    if material.mean() <= 0.5:
        return fallback
    closed = cv.morphologyEx(
        material.astype("B"),
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17)),
        borderType=cv.BORDER_CONSTANT,
        borderValue=0,
    )
    gaps = closed & ~material
    if not gaps.any():
        return fallback
    _, labels, stats, _ = cv.connectedComponentsWithStats(gaps)
    yy, xx = np.where(labels == 1 + stats[1:, 4].argmax())
    yy, xx = yy + y - 24, xx + x - 24
    keep = (yy >= 0) & (xx >= 0) & (yy < im.shape[0]) & (xx < im.shape[1])
    out = np.zeros(im.shape[:2], bool)
    out[yy[keep], xx[keep]] = True
    return out if out.any() else fallback


def collect(root):
    paths = [
        p
        for folder in ("train", "validation")
        for p in sorted(root.glob(folder + "/good/*.png"))
    ]
    limits = np.max([[v for v, _, _ in measure(read(p))] for p in paths], axis=0).clip(
        1
    )
    records = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            rows = measure(im)
            ratios = np.array([v for v, _, _ in rows]) / limits
            j = ratios.argmax()
            if ratios[j] <= 1:
                continue
            strong, weak = outlines(rows[j])
            masks = (strong, weak | strong, interruption(im, j, rows[j][1], strong))
            truth = (
                np.zeros_like(masks[0])
                if group == "good"
                else load_mask(root, group, path, im.shape[:2])
            )
            records[group + "/" + path.stem] = [
                float(ratios[j]),
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "limit": 1,
        "levels": limits.tolist(),
        "examples": len(paths),
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
