"""Recenter damaged repeated parts using votes from both learned edges."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_sector as sector
from .data import read
from .shared_arcs import project, sample
from .shared_dense_archive import write_masks
from .shared_dense_miniature import best, patterns
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack


def learn(training):
    template, count = patterns(training)
    size = round(0.6 * len(template))
    fields = []
    for p in training:
        im = read(p)
        _, (x, y, w) = best(cv.cvtColor(im, cv.COLOR_BGR2GRAY), template)
        fields.append(sample(im, np.array([[x + w // 2, y + w // 2]]), size))
    band = sector.bounds(np.stack(fields))
    if band is None:
        raise ValueError("No recurring bright band")
    return len(template), count, size, band


def candidates(im, band, count):
    inner, outer = band
    g = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (5, 5), 1)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    y, x = np.where(mag > 75)
    vote = np.zeros_like(g, "f")
    # The gradient points into the bright band at either boundary.
    for rad in [inner, -outer]:
        u = np.rint(x - rad * gx[y, x] / mag[y, x]).astype(int)
        v = np.rint(y - rad * gy[y, x] / mag[y, x]).astype(int)
        ok = (u >= 0) & (u < g.shape[1]) & (v >= 0) & (v < g.shape[0])
        np.add.at(vote, (v[ok], u[ok]), 1)
    vote = cv.GaussianBlur(vote, (0, 0), max(1, (outer - inner) / 4))
    side = 2 * (outer // 2 + 1) + 1
    y, x = np.where(
        (vote == cv.dilate(vote, np.ones((side, side), "B"))) & (vote > 0.1)
    )
    a = vote[y, x].argsort()[::-1][:count]
    return np.stack([x[a], y[a]], 1), vote[y[a], x[a]]


def longest(x):
    ids = np.flatnonzero(~x)
    if len(ids) == 0:
        return len(x)
    return int(np.diff(np.r_[ids, ids[0] + len(x)]).max() - 1)


def review(old, point, gap, band, width, limit):
    inner, outer = band
    span = longest(gap)
    if span <= limit or gap.sum() > 2 * len(gap) / 3:
        return old
    _, _, w, h = cv.boundingRect(old.astype("B"))
    if not w or max(w, h) > width:
        return old
    margin = max(1, round((outer - inner) / 8))
    arc = project(old.shape, point, (inner - margin, outer + margin), gap)
    # A short gap only justifies trimming a broad warning at the same spot.
    if span <= len(gap) // 2 and (
        old.sum() <= np.pi * (outer**2 - inner**2) or (old & arc).sum() < arc.sum() / 2
    ):
        return old
    return arc


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))[:96]
    healthy = training + sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    width, count, size, band = learn(training)
    rows = []
    for p in healthy + test:
        im = read(p)
        centers, scores = candidates(im, band, count)
        # Missing peaks cannot serve as evidence of a damaged part.
        pad = count - len(scores)
        centers = np.pad(centers, ((0, pad), (0, 0)))
        rows.append((centers, np.pad(scores, (0, pad)), sample(im, centers, size)))
    c, s, f = map(np.stack, zip(*rows))
    n = len(healthy)
    floor = s[:n].min()
    if floor <= 0:
        raise ValueError("Incomplete healthy inventory")
    yield f"{root.name} width {width} count {count} band {band} floor {floor:.4f}"
    for seed, source in archives:
        archive = load_prior(source)
        prior = [
            unpack(
                archive[root.name, seed, p.relative_to(root).as_posix()], im.shape[:2]
            )
            for p in test
        ]
        net = sector.fit(f[: len(training)], band[0], seed)
        gaps = sector.predict(net, f) > 0
        spans = np.array([[longest(a) for a in b] for b in gaps])
        limit = spans[:n].max()
        yield f"{root.name} {seed} limit {limit}"
        out = list(prior)
        for i, old in enumerate(prior):
            j = i + n
            k = spans[j].argmax()
            if s[j, k] < floor:
                continue
            out[i] = review(old, c[j, k], gaps[j, k], band, width, limit)
            if not np.array_equal(old, out[i]):
                yield f"{root.name} {seed} {test[i].relative_to(root)} span {spans[j, k]} vote {s[j, k]:.3f} area {old.sum()} to {out[i].sum()}"
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_arc_vote_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, out, stream)
        yield from report(root, seed, test, {"prior": prior, "vote": out})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
