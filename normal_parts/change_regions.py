"""Discover regions by predicting change in an independent pair of normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import load_normals
from .surface_choice import choose


def samples(views):
    return np.abs(np.diff(views.astype("f"), axis=0)).mean(3)


def context(values):
    a = np.pad(values, ((0, 0), (2, 2), (2, 2)), mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(a, (5, 5), axis=(1, 2))


@torch.random.fork_rng(devices=[])
def estimate(views, seed):
    if len(views) < 5:
        raise ValueError("Need disjoint image pairs")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = samples(views)
    d = d / max(d.mean(), 1e-5)
    windows = context(d)
    i, y, x = rng.integers(0, d.shape, size=(64000, 3)).T
    X = torch.from_numpy(windows[i, y, x].reshape(-1, 25))
    X[:, 12] = 0
    target = torch.from_numpy(d[(i + len(d) // 2) % len(d), y, x])
    net = nn.Sequential(
        nn.Linear(25, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(450):
        t = torch.randint(len(X), (512,))
        loss = (net(X[t])[:, 0] - target[t]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = []
        for w in windows[::4]:
            x = torch.from_numpy(w.copy().reshape(-1, 25))
            x[:, 12] = 0
            out.append(net(x).numpy().reshape(d.shape[1:]))
    return np.mean(out, 0)


def regions(z):
    if not np.isfinite(z).all() or np.ptp(z) < 1e-6:
        return []
    a = cv.normalize(z, None, 0, 255, cv.NORM_MINMAX).astype("uint8")
    _, m = cv.threshold(a, 0, 1, cv.THRESH_OTSU)
    dist = cv.distanceTransform(np.pad(m, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    level = cv.threshold(np.uint8(dist[m > 0]), 0, 1, cv.THRESH_OTSU)[0]
    k = 2 * int(level) + 1
    op = cv.morphologyEx(
        m,
        cv.MORPH_OPEN,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)),
        borderType=cv.BORDER_CONSTANT,
        borderValue=0,
    )
    num, lab = cv.connectedComponents(m)
    return [(lab == j) & (op > 0) for j in range(1, num) if op[lab == j].any()]


def views(train):
    return np.stack(
        [
            cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
            for im in train[:: max(1, len(train) // 80)]
        ]
    )


def proposals(train, seeds=(42, 7)):
    images = views(train)
    field = np.mean([estimate(images, s) for s in seeds], axis=0)
    return [
        cv.resize(
            m.astype("uint8"),
            (train.shape[2], train.shape[1]),
            interpolation=cv.INTER_NEAREST,
        )
        > 0
        for m in regions(field)
    ]


def recurring(primary, repeat):
    """Keep distinct islands whose majority support is shared across initializations."""
    return [
        a
        for a in primary
        if any(2 * np.count_nonzero(a & b) > max(a.sum(), b.sum()) for b in repeat)
    ]


def stable(train):
    primary = proposals(train)
    if len(primary) < 2:
        return primary
    return recurring(primary, proposals(train, (13, 91)))


def select(train, seed=42):
    masks = stable(train)
    index, _scores, _ = choose(train, masks, seed)
    return None if index is None else masks[index]


def learn(root, archives, seed):
    """Fit the two surface checks after automatic region selection."""
    from . import native_surface, surface_slit

    train = load_normals(root / "train/good")
    mask = select(train)
    if mask is None:
        return lambda original, reduced, prior: prior
    slit = surface_slit.learn_region(root, train, mask, seed)
    del train
    native = native_surface.learn_region(root, archives, mask, seed)

    def inspect(original, reduced, prior):
        return native(original, reduced, slit(reduced, prior))

    return inspect


def collect(root, archives, mode):
    from . import native_surface, surface_indent
    from .surface_slit import split

    train = load_normals(root / "train/good")
    masks = stable(train)
    idx, scores, _ = choose(train, masks, 42)
    result = {
        "boxes": [list(cv.boundingRect(m.astype("uint8"))) for m in masks],
        "scores": scores,
        "index": idx,
    }
    if idx is not None:
        mask = masks[idx]
        if mode == "native":
            del train
            result["record"] = native_surface.collect_region(root, archives, mask)
        elif mode == "slit":
            result["record"] = surface_indent.collect_region(
                root, train, mask, generator=split
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("slit", "native", "discovery"))
    parser.add_argument("--archives", type=Path, default=Path(".."))
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, args.archives, args.mode) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
