"""Learn repeated parts from local contrast and consistency of healthy counts."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import peak_set as peaks
from . import site_mobile_material as mobile
from .data import read
from .site_set_completion_check import report


def small(p):
    im = read(p)
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    )


def crops(im, a, sign):
    k = 2 * a + 1
    score = cv.blur(im.astype("f"), (k, k)) - cv.blur(im.astype("f"), (3, 3))
    score *= sign
    ids = np.argwhere(
        (score == cv.dilate(score, np.ones((a + 1, a + 1), "B"))) & (score > 0)
    )
    ids = ids[((ids >= a) & (ids < np.array(im.shape) - a)).all(1)]
    ids = ids[np.argsort(-score[tuple(ids.T)])[:20]]
    return [im[y - a : y + a + 1, x - a : x + a + 1] for y, x in ids]


def prototypes(images, a, sign):
    samples = [patch for im in images for patch in crops(im, a, sign)]
    if len(samples) < 12:
        return []
    pats = np.stack(samples).astype("f")
    pats -= pats.mean((1, 2), keepdims=True)
    pats /= pats.std((1, 2), keepdims=True).clip(1)
    pats = sum(np.rot90(pats, i, (1, 2)) for i in range(4)) / 4
    cv.setRNGSeed(42)
    return cv.kmeans(
        pats.reshape(len(pats), -1),
        12,
        None,
        (cv.TERM_CRITERIA_MAX_ITER, 30, 0),
        2,
        cv.KMEANS_PP_CENTERS,
    )[2].reshape(12, 2 * a + 1, -1)


def match(im, t):
    v = cv.matchTemplate(im.astype("f"), t, cv.TM_CCOEFF_NORMED)
    ids = np.argwhere(v == cv.dilate(v, np.ones(t.shape, "B")))
    ids = ids[np.argsort(-v[tuple(ids.T)])[:20]]
    return np.pad(v[tuple(ids.T)], (0, 20 - len(ids)), constant_values=-1), ids + len(
        t
    ) // 2


def mine(train, a, sign):
    ts = prototypes(train[::12], a, sign)
    if not len(ts):
        return None
    values = np.array([[match(im, t)[0] for t in ts] for im in train[1::16]])
    lo, hi = np.quantile(values, [0.1, 0.9], axis=0)
    gap = (lo[:, :-1] - hi[:, 1:]) / (1 - hi[:, 1:]).clip(0.01)
    gap[:, 0] = -10
    gap[hi[:, 1:] < 0] = -10
    p, j = np.unravel_index(gap.argmax(), gap.shape)
    return (
        ts[p],
        int(j + 1),
        round(float((lo[p, j] + hi[p, j + 1]) / 2), 5),
        round(float(gap[p, j]), 4),
    )


def discover(train):
    options = [
        mine(train, a, sign)
        for sign in (1, -1)
        for a in (5, 8, 11, 14, 18)
        if 2 * a + 1 <= min(train[0].shape)
    ]
    return max((m for m in options if m is not None), key=lambda m: m[-1], default=None)


def examples(images, t, k):
    n = min(20, k + 5)
    rows = []
    patches = []
    for im in images:
        scores, yx = match(im, t)
        if len(yx) < n:
            raise ValueError("Too few distinct candidates to evaluate the inventory")
        rows.append(np.column_stack([scores[:n], yx[:n, ::-1] * 2 + 0.5]))
        patches.append(
            [
                cv.resize(
                    cv.getRectSubPix(im, (len(t), len(t)), (float(x), float(y))),
                    (24, 24),
                    interpolation=cv.INTER_AREA,
                )
                for y, x in yx[:n]
            ]
        )
    return np.stack(rows), np.array(patches, dtype="f") / 255


def features(patches, block=1):
    # Pool quarter turns to compare parts with varying orientation.
    x = sum(np.rot90(patches, i, (2, 3)) for i in range(4)) / 4
    if block > 1:
        x = x.reshape(*x.shape[:2], 24 // block, block, 24 // block, block).mean((3, 5))
    return x.reshape(*x.shape[:2], -1)


def evaluate(root):
    train, val = (
        [small(p) for p in sorted(root.glob(pattern))]
        for pattern in ("train/good/*.png", "validation/good/*.png")
    )
    model = discover(train)
    if model is None:
        return
    t, k, cut, gap = model
    print(root.name, len(t), k, cut, gap, flush=True)
    if gap <= 0:
        return
    rows, x = examples(train, t, k)
    clean, v = examples(val, t, k)
    print(
        "raw validation",
        ((clean[:, :, 0] > cut).sum(1) == k).sum(),
        len(val),
        flush=True,
    )
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    test, z = examples(map(small, paths), t, k)
    pop = peaks.Population(len(t) // 2, k, cut, gap)
    region = peaks.support(shape, rows[:, :k, 1:], 2 * pop.radius)
    methods = [(test, cut, None, None)]
    for seed in (42, 7):
        net = mobile.fit(x, k, seed)
        valid = mobile.rescore(net, v, clean)
        limit = mobile.cutoff(valid, k)
        hits = ((valid[:, :, 0] > limit).sum(1) == k).sum()
        # Preserve candidate order for the type assignments.
        scored = test.copy()
        with torch.no_grad():
            data = torch.from_numpy(z).flatten(0, 1).unsqueeze(1)
            scored[:, :, 0] = (
                torch.cat([net(mobile.sets.normalize(b)) for b in data.split(256)])
                .numpy()
                .reshape(z.shape[:2])
            )
        methods.append((scored, limit, None, None))
        for block, shuffle in ((1, False), (1, True), (3, False), (3, True)):
            classifier, expected, rate = peaks.analyze(
                features(x[:, :k], block), features(v[:, :k], block), seed, shuffle
            )
            print(seed, hits, block, shuffle, expected, rate, flush=True)
            with torch.no_grad():
                labels = (
                    classifier(torch.from_numpy(features(z, block))).squeeze(-1).numpy()
                    > 0
                )
            methods.append((scored, limit, labels, expected))
    counts = []
    for i, p in enumerate(paths):
        mask = (
            np.zeros(shape, bool)
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
        )
        row = []
        for candidates, limit, types, expected in methods:
            pred = peaks.outline(
                pop,
                region,
                candidates[i],
                candidates[i, :, 0] > limit,
                None if types is None else types[i],
                expected,
                True,
            )
            row.append([pred.sum(), mask.sum(), (mask & pred).sum()])
        counts.append(row)
    report(root.name, np.array(counts), [p.parent.name for p in paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in parser.parse_args().roots:
        evaluate(root)
