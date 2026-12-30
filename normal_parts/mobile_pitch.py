"""Identify clusters of periodic texture without a close normal counterpart."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.fft import rfft2

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_spectrum import discover as elongated
from .mobile_spectrum import margins
from .mobile_surround import accessible, templates


def field(im, region):
    win = np.hanning(32).astype("f")
    hp = im.astype("f") - cv.GaussianBlur(im.astype("f"), (13, 13), 2)
    p = np.lib.stride_tricks.sliding_window_view(hp, (32, 32))[::8, ::8]
    z = p * win[:, None] * win
    f = abs(rfft2(z))
    k = f.reshape(*f.shape[:2], -1).argmax(-1)
    y, x = np.unravel_index(k, f.shape[2:])
    y = np.where(y >= 16, y - 32, y)
    power = f.max((2, 3))
    conf = power / (np.linalg.norm(z, axis=(2, 3)) + 8)
    valid = region[16:-15:8, 16:-15:8]
    conf *= valid
    return np.stack([x, y, power, conf], -1).astype("f")


def clusters(f):
    x, y, _, c = f.transpose(2, 0, 1)
    r = np.hypot(x, y)
    votes = []
    for a, b in np.unique(f[(c > 6) & (r >= 4), :2], axis=0):
        nz = (abs(x - a) + abs(y - b) <= 1) & (c > 5) & (r >= 4)
        _, labels, st, _ = cv.connectedComponentsWithStats(nz.astype("B"))
        for k in np.unique(labels[(x == a) & (y == b) & (c > 6)]):
            if k == 0 or st[k, 4] < 3:
                continue
            sel = labels == k
            keep = sel & (x == a) & (y == b)
            score = float(np.sqrt((np.maximum(c[keep] - 5, 0) ** 2).sum()))
            votes.append((score, float(np.hypot(a, b)), int(a), int(b), sel))
    return sorted(votes, key=lambda v: -v[0])


def describe(im, margin):
    region = accessible(im, margin)
    f = field(im, region)
    rows = clusters(f)
    roi = cv.erode(region.astype("B"), np.ones((41, 41), "B"))
    z = []
    for score, r, a, b, sel in rows:
        active = sel & (f[:, :, 0] == a) & (f[:, :, 1] == b)
        y, x = np.where(active)
        if len(y) < 3:
            continue
        pts = np.stack([x, y], 1) * 8 + 16
        if roi[pts[:, 1], pts[:, 0]].mean() <= 0.8:
            continue
        vals = f[:, :, 2:][active]
        bright = im[pts[:, 1], pts[:, 0]].astype("f")
        strength = vals[:, 0]
        feat = [r, len(x), score, np.median(strength), np.median(bright), bright.std()]
        z.append((feat, pts, np.array([a, b])))
    return z


def transform(f):
    r, n, s, p, b, v = np.moveaxis(np.asarray(f), -1, 0)
    return np.stack(
        [r * 2, np.log(n), np.log(s + 1), np.log(p + 30) * 1.5, b / 55, v / 30], -1
    )


def distances(q, bank):
    x = transform(q)
    delta = x[:, None] - bank
    # Shorter or less coherent samples are allowed to match a stronger example.
    delta[:, :, 1:3] = delta[:, :, 1:3].clip(0)
    d = np.linalg.norm(delta, axis=2)
    return np.partition(d, 3)[:, :4].mean(1) * np.sqrt(q[:, 2])


def proportions(ts, level):
    ratios = []
    for t in ts:
        widths = (t > level).sum(0)
        mid = len(widths) // 2
        body = float(np.median(widths[mid - 3 : mid + 4]))
        if not body:
            continue
        tip = widths[mid:]
        # Separate the head from one-pixel changes in shaft width.
        high = tip > (body + tip.max()) / 2
        if high.any():
            ratios.append([high.sum() / body, tip.max() / body, 4 * body])
    return np.median(ratios, axis=0) if ratios else None


def outline(im, rows, j, ratio):
    f, p, direction = rows[j]
    pts = np.concatenate(
        [
            q
            for h, q, _ in rows
            if abs(h[0] - f[0]) < 0.4 and np.linalg.norm(q.mean(0) - p.mean(0)) < 32
        ]
    )
    rect = cv.minAreaRect(pts.astype("f"))
    center, (w, h), angle = rect
    if h > w:
        w, h, angle = h, w, angle + 90
    theta = np.deg2rad(angle)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])

    def box(center, w, h):
        m = np.zeros(im.shape, "B")
        cv.fillConvexPoly(
            m,
            np.int32(
                np.rint(cv.boxPoints((tuple(center), (float(w), float(h)), angle)))
            ),
            1,
        )
        return m > 0

    first = box(center, w + 12, h + 12)
    if w > 1.8 * max(h, 8) and abs(direction @ u) < 0.7 * f[0]:
        return None
    if w < 1.8 * max(h, 8):
        return first, first
    # Geometric mean of normal and observed widths limits extrapolation
    # when only a few rows of the repeated pattern are visible.
    length, width = np.sqrt(max(h, 8) * ratio[2]) * ratio[:2]
    ends = []
    for side in (-1, 1):
        a = center + side * (w / 2 + length / 2 + 4) * u
        grid = a + np.arange(-12, 13)[:, None, None] * u + np.arange(-8, 9)[:, None] * v
        vals = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR).astype("f")
        ends.append((float(vals.std()), a))
    head = box(max(ends, key=lambda e: e[0])[1], length, width)
    return first, first | head


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    train = np.stack([gray(p) for p in paths[:64]])
    spec = discover(train)
    if spec[0] < 0.6:
        return None
    train = np.stack([gray(p) for p in paths])
    found = elongated(train, spec)
    if found is None:
        return None
    level, _, pairs = found
    ratio = proportions(templates(train, pairs), level)
    if ratio is None:
        return None

    def load(path):
        return cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)

    raw = [load(p) for p in paths]
    margin = margins(train, raw, spec, radius_scale=2)
    if margin is None:
        return None
    features = [f for im in raw for f, _, _ in describe(im, margin)]
    if len(features) < 4:
        return None
    bank = transform(features)

    def inspect(im):
        rows = describe(im, margin)
        if not rows:
            return 0.0, rows, 0
        scores = distances(np.array([r[0] for r in rows]), bank)
        j = scores.argmax()
        return float(scores[j]), rows, j

    limit = max(inspect(load(p))[0] for p in sorted(root.glob("validation/good/*.png")))
    records = {}
    for g in GROUPS:
        for path in sorted((root / "test" / g).glob("*.png")):
            im = load(path)
            score, rows, j = inspect(im)
            if score <= 2 * limit:
                continue
            masks = outline(im, rows, j, ratio)
            if masks is None:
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
    return {
        "limit": 2 * limit,
        "images": records,
        "ratios": ratio.tolist(),
        "examples": len(bank),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
