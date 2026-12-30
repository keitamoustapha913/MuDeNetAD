"""Compare orientation and appearance of an inner texture and its surrounding frame."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .variant_extent import discover
from .variant_positions import align, bounds, highpass, patches, peak


def residual(p, xy, mean, sd):
    r = len(mean) // 2
    patch = cv.getRectSubPix(p, (2 * r + 1, 2 * r + 1), tuple(map(float, xy)))
    z = np.max(np.abs(patch.astype("f") - mean) / (sd + 10), 2)
    yy, xx = np.indices(z.shape) - r
    z[(abs(xx) > 0.72 * r) | (abs(yy) > 0.72 * r)] = 0
    return z


def references(train, ids, layout):
    _, b, c, d, center, _, end = layout
    scale = train.shape[1] / 96
    r = round((c - b) * scale * 0.41)
    xy = (round(center * scale), round((b + c) * scale / 2))
    bottom = (xy[0], round((d + end - 2) * scale / 2))
    if r < 6 or any(
        min(x, train.shape[2] - 1 - x) < 2 * r or min(y, train.shape[1] - 1 - y) < 2 * r
        for x, y in (xy, bottom)
    ):
        return None
    gray = np.stack([cv.cvtColor(p, cv.COLOR_BGR2GRAY) for p in train])
    high = np.stack([highpass(p) for p in gray])
    first = [align(high[ids == j], xy, (r, r)) for j in np.unique(ids)]
    points = np.array([peak(im, first[j]) for im, j in zip(high, ids, strict=True)])
    if points[:, 2].min() < 0.3 or np.max(abs(points[:, :2] - xy)) > r:
        return None
    a, b, c, d = bounds(gray, points, r, r)
    second = align(high, bottom, (r, r // 2))
    lower = np.array([peak(im, second) for im in high])
    spread = np.array([(points[:, 0] - lower[:, 0]).std(), points[:, 1].std()])
    outer = round(1.6 * r)
    frame = patches(high, points, outer).mean(0)
    inner = round(0.86 * r)
    frame[outer - inner : outer + inner + 1, outer - inner : outer + inner + 1] = 0
    return (
        r,
        xy,
        first,
        points,
        (a, b, c, d),
        spread,
        frame,
        second,
        bounds(gray, lower, r, r // 2),
    )


def fit(train, val, ids, layout):
    refs = references(train, ids, layout)
    if refs is None:
        return None
    r, xy, first, points, (a, b, c, d), spread, frame, _, _ = refs
    outer = len(frame) // 2
    diagonal = cv.warpAffine(
        frame, cv.getRotationMatrix2D((outer, outer), 45, 1), frame.shape[::-1]
    )
    bank = patches(train, points, r)
    means = np.stack([bank[ids == j].mean(0) for j in np.unique(ids)]).astype("B")
    sd = np.stack([bank[ids == j].std(0) for j in np.unique(ids)])
    templates = [np.rot90(t, j) for j in range(4) for t in first]

    def measure(p):
        h = highpass(cv.cvtColor(p, cv.COLOR_BGR2GRAY))
        x, y = xy
        crop = h[y - 2 * r : y + 2 * r + 1, x - 2 * r : x + 2 * r + 1]
        matches = np.array([peak(crop, t) for t in templates])
        i = matches[:, 2].argmax()
        u, v, score = matches[i]
        pos = (int(u + x - 2 * r), int(v + y - 2 * r))
        turn, j = divmod(int(i), len(first))
        z = residual(p, pos, means[j], sd[j])
        value = float(cv.GaussianBlur(z, (0, 0), 1).max())
        return pos, score, turn, z, value, peak(h, frame), peak(h, diagonal)

    healthy = [measure(p) for batch in (train, val) for p in batch]
    if any(row[2] or row[6][2] >= row[5][2] for row in healthy):
        return None
    strength = float(min(row[1] for row in healthy))
    limit = 2 * max(row[4] for row in healthy)

    def infer(p):
        (x, y), score, turn, z, value, upright, tilted = measure(p)
        base = np.zeros(p.shape[:2], "B")
        if tilted[2] > upright[2]:
            x, y = tilted[:2]
            mid = (x + (a + b) / 2, y + (c + d) / 2)
            size = (b - a + 1, d - c + 1)
            cv.fillConvexPoly(
                base, np.rint(cv.boxPoints((mid, size, 45))).astype("i"), 1
            )
            combined = base.copy()
            cv.fillConvexPoly(
                combined,
                np.rint(
                    cv.boxPoints((mid, tuple(map(float, size + 4 * spread)), 0))
                ).astype("i"),
                1,
            )
            return "frame", base, combined
        if turn == 2 and score >= strength:
            cv.rectangle(base, (x + a, y + c), (x + b, y + d), 1, -1)
            symbol = np.zeros_like(base)
            cv.circle(symbol, tuple(upright[:2]), round(0.47 * r), 1, -1)
            return "symbol", base, symbol
        if turn == 0 and score >= 0.75 * strength and value > limit:
            cv.circle(base, (x, y), round(0.47 * r), 1, -1)
            detail = np.zeros_like(base)
            detail[y - r : y + r + 1, x - r : x + r + 1] = (
                cv.GaussianBlur(z, (0, 0), 0.7) > limit * 0.45
            )
            return "detail", base, detail
        return None

    return infer, limit, strength, spread.tolist()


def variant_loader(root, seed, train_images=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train_images is None:
        train_images = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = discover(train_images, seed)
    if found is None:
        return None
    _, ids, turns, layout, _ = found

    def load(g):
        if images is not None:
            return images[g]
        batch = []
        for path in paths(g):
            im = np.rot90(read(path), turns)
            scale = 320 / im.shape[0]
            batch.append(
                cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            )
        return np.stack(batch)

    return paths, load, ids, turns, layout


def collect(root, seed, train_images=None, images=None):
    loader = variant_loader(root, seed, train_images, images)
    if loader is None:
        return None
    paths, load, ids, turns, layout = loader
    fitted = fit(load("train"), load("val"), ids, layout)
    if fitted is None:
        return None
    infer, limit, strength, spread = fitted
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = infer(im)
            if result is None:
                continue
            kind, *opts = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(
                    np.rot90(m, -turns), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                kind,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "strength": strength, "spread": spread, "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)

    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
