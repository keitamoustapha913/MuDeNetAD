"""Discover a changing material, its extent and a related texture from normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("level", "identity", "solid", "visible")


def cluster(x, k, seed):
    cv.setRNGSeed(seed)
    _, ids, _ = cv.kmeans(x, k, None, (3, 100, 0.0001), 10, cv.KMEANS_PP_CENTERS)
    ids = ids.ravel()
    d = cdist(x, x)
    m = np.array([d[:, ids == i].mean(1) for i in range(k)]).T
    a = m[np.arange(len(x)), ids]
    m[np.arange(len(x)), ids] = np.inf
    b = m.min(1)
    return float((1 - a / b.clip(1e-8)).mean()), ids


def runs(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def discover(train, seed):
    x = train.mean((1, 2))
    if len(x) < 6 or np.max(x.std(0)) < 0.01:
        return None
    score, ids = max((cluster(x, k, seed) for k in range(2, 7)), key=lambda a: a[0])
    if score < 0.75 or np.bincount(ids).min() < 0.1 * len(train):
        return None
    means = np.stack([train[ids == j].mean(0) for j in range(ids.max() + 1)])
    between = means.var(0).sum(2)
    within = ((train - means[ids]) ** 2).sum(3).mean(0)
    role = (between > 0.01) & (between > within)
    if not role.any():
        return None
    # Orient the long axis so the largest exterior margin comes first.
    axis = int(np.argmax(np.ptp(np.argwhere(role), axis=0)))
    role = np.rot90(role, axis)
    i = np.where(role)[0]
    turns = axis + 2 * int(i.min() < len(role) - 1 - i.max())
    role = np.rot90(role, turns - axis)
    between = np.rot90(between, turns)
    mass = role.sum(1)
    bands = [(a, b) for a, b in runs(mass >= mass.max() * 0.35) if b - a >= 5]
    if len(bands) != 2:
        return None
    (a, b), (c, d) = bands
    size = c - b
    center = int(np.round(np.where(role)[1].mean() + 0.5))
    half = max(1, round(mass.max() / 6))
    width = between.shape[1]
    if (
        size < 10
        or a <= size
        or center - size // 2 < 0
        or center + (size + 1) // 2 > width
    ):
        return None
    widths = (between > 0.005).sum(1)
    if not np.any(widths[d:]):
        return None
    end = int(np.where(widths > 0)[0].max() + 1)
    return score, ids, turns, (a, b, c, d, center, half, end), widths


@torch.random.fork_rng(devices=[])
def profile(train, ids, layout, seed):
    torch.manual_seed(seed)
    a, b, c, d, center, h, _end = layout

    def slices(images):
        return images[:, :, center - h : center + h].mean(2)

    x = slices(train)
    u = x[:, a - (c - b) : a - 3]
    vals = np.concatenate([u, x[:, a : b - 1], x[:, c + 2 : d]], 1)
    y = np.zeros(vals.shape[:2], dtype=int)
    y[:, u.shape[1] :] = ids[:, None] + 1
    net = nn.Sequential(
        nn.Linear(3, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, int(ids.max()) + 2),
    )
    x = torch.tensor(vals.reshape(-1, 3))
    y = torch.tensor(y.flatten())
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        ix = torch.randint(len(y), (512,))
        loss = nn.functional.cross_entropy(net(x[ix] * 5), y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(images):
        return net(torch.tensor(slices(images) * 5)).softmax(-1).numpy()

    return pred


def crop(images, layout):
    _, b, c, _, center, _, _ = layout
    start = center - (c - b) // 2
    patch = images[:, b:c, start : start + c - b]
    return np.stack([x - cv.blur(x, (5, 5)) for x in patch])


@torch.random.fork_rng(devices=[])
def identity(images, ids, layout, seed):
    torch.manual_seed(seed)
    k = int(ids.max()) + 1
    x = torch.tensor(crop(images, layout)).permute(0, 3, 1, 2)
    y = torch.tensor(ids, dtype=torch.long)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3),
        nn.SiLU(),
        nn.AdaptiveMaxPool2d(1),
        nn.Flatten(),
        nn.Linear(24, 4 * k),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(500):
        a = torch.randint(len(y), (64,))
        loss = nn.functional.cross_entropy(
            net(torch.rot90(x[a], j % 4, (2, 3)) * 10), y[a] + k * (j % 4)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(images):
        return (
            net(torch.tensor(crop(images, layout)).permute(0, 3, 1, 2) * 10)
            .softmax(-1)
            .numpy()
        )

    return pred


def measurements(p, q, layout):
    a, b, c, d, _, _, end = layout
    start = a - (c - b) - 1
    front = np.cumsum(p[:, start : b - 1, 0] - 0.5, 1).argmax(1) + start + 1
    tail = p[:, c + 2 : d - 1].mean(1)
    empty = (front >= b - 5) & (tail[:, 0] > 0.5)
    front = np.where(empty, end, front)
    label = q.argmax(1)
    conflict = (
        (label < p.shape[2] - 1)
        & (q.max(1) > 0.9)
        & (tail[:, 1:].max(1) > 0.8)
        & (label != tail[:, 1:].argmax(1))
    )
    return front, conflict


def masks(image, layout, widths, normal, level, conflict):
    a, b, c, d, center, h, end = layout
    y, x = np.indices(image.shape[:2])
    # Follow the visible object's transverse displacement.
    bright = image.max(2) > 0.1
    columns = bright[a:d].sum(0)
    pos = np.flatnonzero(columns > (d - a) / 2)
    mid = (pos.min() + pos.max() + 1) / 2 if len(pos) else center
    dx = np.abs(x + 0.5 - mid)
    w = widths.astype(float).copy()
    w[:a] = w[a]
    w[b:c] = np.median(w[c:d])
    w[d:end] = np.median(w[c:d])
    w[end:] = w[end - 1]
    full = dx < w[:, None] / 2
    gap = c - b
    terminal = min(len(image), end + round(h * 1.5))
    barrier = ((y >= b) & (y < c) & (dx < gap / 2)) | (
        (y >= d) & (y < end - 2) & (dx < gap / 2)
    )
    if level >= end or conflict:
        level = terminal
    elif level >= b - 5:
        level = c
    slab = full & (y >= min(level, normal)) & (y < max(level, normal))
    visible = slab & ~barrier
    return [
        visible if not conflict else np.zeros_like(visible),
        visible if conflict else np.zeros_like(visible),
        slab,
        visible,
    ]


def collect(root, seed, images=None):
    def load(g):
        if images is not None:
            return images[g]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([thumbnail(read(p)) for p in sorted(folder.glob("*.png"))])

    train = load("train")
    found = discover(train, seed)
    if found is None:
        return None
    score, ids, turns, layout, widths = found

    def rotate(batch):
        return np.ascontiguousarray(np.rot90(batch, turns, (1, 2)))

    train = rotate(train)
    p = profile(train, ids, layout, seed)
    q = identity(train, ids, layout, seed)
    val = rotate(load("val"))
    front, conflicts = measurements(p(val), q(val), layout)
    if conflicts.any():
        return None
    low, normal, high = map(int, np.percentile(front, [0, 50, 100]))
    records = {}
    for g in GROUPS:
        batch = rotate(load(g))
        levels, flags = measurements(p(batch), q(batch), layout)
        paths = sorted((root / "test" / g).glob("*.png"))
        for path, im, level, flag in zip(paths, batch, levels, flags, strict=True):
            if low <= level <= high and not flag:
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            opts = masks(im, layout, widths, normal, level, flag)
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                int(level),
                bool(flag),
                [
                    count(
                        cv.resize(
                            np.uint8(np.rot90(m, -turns)),
                            shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0,
                        truth,
                    )[1:]
                    for m in opts
                ],
            ]
    return {
        "score": score,
        "counts": np.bincount(ids).tolist(),
        "turns": turns,
        "layout": list(layout),
        "limits": [low, normal, high],
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
