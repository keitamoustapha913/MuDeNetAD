"""Refine reflective objects using transverse valleys and consistent color coverage."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from . import mobile_ridge as ridge
from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_spectrum import margins


def refine(im, row):
    length, (x, y, a, b), view = row
    u = np.array([a - x, b - y]) / length
    v = np.array([-u[1], u[0]])
    yy, xx = np.indices(im.shape, dtype="f")
    t = (xx - x) * u[0] + (yy - y) * u[1]
    r = (xx - x) * v[0] + (yy - y) * v[1] + 25
    current = ridge.outline(im, row)[1]
    if not current.any():
        return current, current
    left, right = t[current].min(), t[current].max()
    prof = np.median(view, axis=1)
    mins = np.where((prof[1:-1] <= prof[:-2]) & (prof[1:-1] <= prof[2:]))[0] + 1
    c = ridge.measure(row)[1]
    mins = mins[prof[mins] < 0.7 * prof[c]]
    if not (np.any(mins < c) and np.any(mins > c)):
        return current, current
    lo = max(mins[mins < c], default=0)
    hi = min(mins[mins > c], default=50)
    body = (r >= lo) & (r <= hi) & (t >= left) & (t <= right)
    result = body.copy()
    center = (lo + hi) / 2
    width = hi - lo
    for end in (left, right):
        # test whether there is bright material outside both sides
        around = abs(t - end) < width * 0.35
        above = (r > hi) & (r <= hi + width * 0.25) & around
        below = (r < lo) & (r >= lo - width * 0.25) & around
        if not above.any() or not below.any():
            continue
        vals = [np.percentile(im[k], 90) for k in (above, below)]

        if vals[0] > prof[hi] + 0.15 * (prof[c] - prof[hi]) and vals[1] > prof[
            lo
        ] + 0.15 * (prof[c] - prof[lo]):
            result |= (abs(t - end) < width * 0.2) & (abs(r - center) <= width)
    return [body, result]


def differences(im):
    b, g, r = cv.split(im.astype("i2"))
    return (r - b, b - r, r - g, g - r, b - g, g - b)


def totals(fields):
    return np.array([np.sum(q > 30) for q in fields])


def hull(z, level):
    m = cv.morphologyEx(np.uint8(z > level), cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    n, labels, st, _ = cv.connectedComponentsWithStats(m)
    if n == 1:
        return m > 0
    region = np.uint8(labels == 1 + st[1:, 4].argmax())
    cv.fillConvexPoly(region, cv.convexHull(cv.findNonZero(region)), 1)
    return region > 0


def color(im, limits):
    fields = differences(im)
    ratios = totals(fields) / limits
    a, b = np.argsort(ratios)[-2:]
    if ratios[a] <= 1.5:
        return None
    evidence = np.minimum(fields[a], fields[b])
    return float(ratios[a]), hull(evidence, 30), hull(evidence, 15)


def collect(root, prior):
    paths = sorted(root.glob("train/good/*.png"))
    spec = discover(np.stack([gray(p) for p in paths[:64]]))
    if spec[0] < 0.6:
        return None
    raw = [cv.cvtColor(read(p), cv.COLOR_BGR2GRAY) for p in paths]
    margin = margins([gray(p) for p in paths], raw, spec, radius_scale=2)
    if margin is None:
        return None
    normal = paths + sorted(root.glob("validation/good/*.png"))
    limits = np.max([totals(differences(read(p))) for p in normal], axis=0).clip(1)
    records = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            key = group + "/" + path.stem
            im = read(path)
            z = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            result = color(im, limits)
            if key in prior["images"]:
                score, row = ridge.peak(z, margin)
                if score <= prior["limit"]:
                    raise ValueError("Ridge reference changed")
                mode = "ridge"
                masks = refine(z, row)
            elif result is not None:
                mode = "color"
                score, *masks = result
            else:
                continue
            truth = (
                np.zeros_like(z, bool)
                if group == "good"
                else load_mask(root, group, path, z.shape)
            )
            records[key] = [
                mode,
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limits": limits.tolist(), "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    prior = json.loads(Path("normal_parts_mobile_ridge_results.json").read_text())
    print(
        json.dumps(
            {p.name: collect(p, prior[p.name]) for p in args.roots}, allow_nan=False
        )
    )
