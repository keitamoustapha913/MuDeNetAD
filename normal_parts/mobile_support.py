"""Verify elongated matches before assigning foreign material to a residual."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, gray
from .mobile_surround import accessible, color, fit_inventory, match, occupied
from .site_debris import detailprob


def support(im, parts, lengths):
    values = []
    for (_, p, d), w in zip(parts, lengths, strict=True):
        # Learned half-resolution lengths equal full-resolution half-lengths.
        v = np.array([-d[1], d[0]])
        grid = (
            p
            + np.linspace(-w * 0.86, w * 0.86, 40)[:, None] * d
            + np.arange(-5, 6)[:, None, None] * v
        )
        profile = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR).mean(0)
        values.append(float(np.quantile(profile, 0.1)))
    return min(values)


def residual(im, peaks, parts, prob, lengths, margin):
    m = occupied(im, parts, lengths)
    for x, y, _ in peaks:
        cv.circle(m, (round(2 * x), round(2 * y)), 28, 1, -1)
    roi = cv.erode(accessible(im, margin).astype("B"), np.ones((31, 31), "B"))
    bit = np.uint8((m == 0) & (roi > 0) & (prob > 0.7))
    closed = cv.morphologyEx(bit, cv.MORPH_CLOSE, np.ones((21, 21), "B"))
    n, labels, st, _ = cv.connectedComponentsWithStats(closed)
    if n == 1:
        return np.zeros_like(im, bool)
    return labels == 1 + st[1:, 4].argmax()


def envelope(mask):
    if not mask.any():
        return mask.copy()
    out = np.zeros_like(mask, "B")
    cv.fillConvexPoly(out, cv.convexHull(cv.findNonZero(mask.astype("B"))), 1)
    return cv.dilate(out, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))) > 0


def collect(root, seeds):
    fit = fit_inventory(root, seeds, radius_scale=2)
    if fit is None:
        return dict.fromkeys(seeds)
    level, lengths, examples, margin, read, locate, ts, nets = fit
    results = {
        s: {
            "examples": examples,
            "level": level,
            "limit": 0,
            "unchecked": 0,
            "extra": 0.0,
            "images": {},
        }
        for s in seeds
    }
    for g in ("val", *GROUPS):
        folder = root / ("validation/good" if g == "val" else "test/" + g)
        for p in sorted(folder.glob("*.png")):
            im = read(p)
            points = locate(gray(p), extra=1)
            peaks, extra = points[:-1], float(points[-1, 2])
            if g == "val":
                for record in results.values():
                    record["extra"] = max(record["extra"], extra)
            parts = match(im, ts, level, peaks, margin, lengths)
            if min(peaks[:, 2]) < 0.52 or min(x[0] for x in parts) < 0.53:
                continue
            brightness = support(im, parts, lengths)
            for s, net in nets.items():
                record = results[s]
                mask = residual(
                    im, peaks, parts, detailprob(net, color(im)), lengths, margin
                )
                area = int(mask.sum())
                if g == "val":
                    record["unchecked"] = max(record["unchecked"], area)
                    if brightness > level:
                        record["limit"] = max(record["limit"], area)
                elif brightness > level and area > 1.75 * record["limit"]:
                    wide = envelope(mask)
                    truth = (
                        np.zeros_like(mask)
                        if g == "good"
                        else load_mask(root, g, p, mask.shape)
                    )
                    record["images"][g + "/" + p.stem] = [
                        brightness,
                        extra,
                        int(truth.sum()),
                        [count(m, truth)[1:] for m in (mask, wide)],
                    ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in collect(root, rows).items():
            rows[seed][root.name] = record
    print(json.dumps(rows, allow_nan=False))
