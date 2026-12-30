"""Learn the normal upper bound on smooth, high-contrast elongated material."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_spectrum import margins
from .mobile_surround import accessible


def lines(im, margin):
    roi = cv.erode(accessible(im, margin).astype("B"), np.ones((31, 31), "B"))
    lines = cv.createLineSegmentDetector(0).detect(im)[0]
    if lines is None:
        return []
    out = []
    for x, y, u, v in lines.reshape(-1, 4):
        length = np.hypot(u - x, v - y)
        if length < 60:
            continue
        t = np.linspace(0.05, 0.95, 64).astype("f")
        dy, dx = (v - y) / length, (u - x) / length
        r = np.arange(-25, 26, dtype="f")[:, None]
        xx = x + (u - x) * t - dy * r
        yy = y + (v - y) * t + dx * r
        if cv.remap(roi, xx[25:26], yy[25:26], cv.INTER_NEAREST).mean() < 0.9:
            continue
        view = cv.remap(im, xx, yy, cv.INTER_LINEAR).astype("f")
        out.append((float(length), (x, y, u, v), view))
    return out


def measure(row):
    length, _, view = row
    # Locate a bright ridge near the detected edge, then sample along its axis.
    center = int(np.argmax(view.mean(1)[13:38]) + 13)
    v = view[center - 10 : center + 11]
    contrast = np.minimum(v[10] - v[0], v[10] - v[-1])
    rough = np.abs(np.diff(v, axis=1)).mean(0)
    return float(
        length * max(0, np.median(contrast) - 40) / (1 + np.median(rough)) ** 2
    ), center


def outline(im, row):
    length, (x, y, u, v), view = row
    center = measure(row)[1]
    profile = np.median(view, axis=1)
    bg = max(profile[center - 10], profile[center + 10])
    cut = bg + 0.04 * (profile[center] - bg)
    left = right = center
    while left > 0 and profile[left - 1] > cut:
        left -= 1
    while right < 50 and profile[right + 1] > cut:
        right += 1
    radius = (right - left + 1) * 0.75
    t = np.arange(-60, round(length) + 61, dtype="f")
    dy, dx = (v - y) / length, (u - x) / length
    r = np.arange(-4, 5, dtype="f")[:, None] + center - 25
    z = cv.remap(im, x + dx * t - dy * r, y + dy * t + dx * r, cv.INTER_LINEAR).mean(0)
    active = z > bg + 0.30 * (profile[center] - bg)
    i = 60
    j = len(z) - 61
    while i > 0 and active[i - 1]:
        i -= 1
    while j + 1 < len(z) and active[j + 1]:
        j += 1
    yy, xx = np.indices(im.shape, dtype="f")
    along = (xx - x) * dx + (yy - y) * dy
    across = (yy - y) * dx - (xx - x) * dy - ((left + right) * 0.5 - 25)
    return [
        (abs(across) <= w) & (along >= a) & (along <= b)
        for w, a, b in [(radius, 0, length), (radius, t[i] - 2, t[j] + 2)]
    ]


def peak(im, margin):
    rows = lines(im, margin)
    if not rows:
        return 0.0, None
    best = max(rows, key=lambda row: measure(row)[0])
    return measure(best)[0], best


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    train = np.stack([gray(p) for p in paths[:64]])
    spec = discover(train)
    if spec[0] < 0.6:
        return None

    def load(path):
        return cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)

    raw = [load(p) for p in paths]
    # For thin objects use one landmark radius of padding in full-size pixels.
    # Wider inventory masks include high-contrast seams along the enclosure.
    margin = margins([gray(p) for p in paths], raw, spec, radius_scale=2)
    if margin is None:
        return None
    limit = max(peak(im, margin)[0] for im in raw)
    for p in sorted(root.glob("validation/good/*.png")):
        limit = max(limit, peak(load(p), margin)[0])
    records = {}
    for g in GROUPS:
        for p in sorted((root / "test" / g).glob("*.png")):
            im = load(p)
            score, row = peak(im, margin)
            if score <= limit:
                continue
            masks = outline(im, row)
            truth = (
                np.zeros_like(im, bool)
                if g == "good"
                else load_mask(root, g, p, im.shape)
            )
            records[g + "/" + p.stem] = [
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
