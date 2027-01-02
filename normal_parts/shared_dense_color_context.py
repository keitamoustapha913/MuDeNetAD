"""Use synthetic color shifts to rank disconnected warnings on healthy references."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack

SIDE = 21


def local(im, side=SIDE):
    b, g, r = cv.split(im.astype("f"))
    v = (b + g + r) / 3
    avg = cv.blur(v, (side, side))
    std = np.sqrt((cv.blur(v * v, (side, side)) - avg * avg).clip(0))
    return np.stack(
        [
            avg / 128,
            std / 32,
            cv.blur(b - r, (side, side)) / 10,
            cv.blur(g - (b + r) / 2, (side, side)) / 5,
        ],
        -1,
    )


@torch.random.fork_rng(devices=[])
def train(images, seed):
    torch.manual_seed(seed)
    data = torch.tensor(
        np.concatenate([local(im)[::8, ::8].reshape(-1, 4) for im in images])
    )
    net = nn.Sequential(
        nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(600):
        batch = data[torch.randint(len(data), (512,))]
        alt = batch.clone()
        alt[:, 2:] += torch.randn_like(alt[:, 2:])
        loss = (
            nn.functional.softplus(net(batch)).mean()
            + nn.functional.softplus(-net(alt)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def calibrate(images, net):
    return max(net(torch.tensor(local(im)[::3, ::3])).max().item() for im in images)


def select(old, evidence, limit):
    """Retain the original mask unless a warning exceeds the healthy maximum."""
    strong = np.zeros_like(old)
    strong[old] = evidence > limit
    if not strong.any():
        return old, old
    _, labels = cv.connectedComponents(old.astype("B"))
    keep = np.isin(labels, np.unique(labels[strong]))
    nearby = cv.distanceTransform((~keep).astype("B"), cv.DIST_L2, 5) <= SIDE
    return keep, np.isin(labels, np.unique(labels[old & nearby]))


def review(path, old, net, limit):
    if not old.any() or cv.connectedComponents(old.astype("B"))[0] <= 2:
        return old, old
    evidence = net(torch.tensor(local(read(path))[old])).numpy().ravel()
    return select(old, evidence, limit)


def preserve_repeats(old, nearby):
    """Keep collective warnings when substantial pieces share a footprint."""
    if np.array_equal(old, nearby):
        return old
    stats = cv.connectedComponentsWithStats(old.astype("B"))[2][1:]
    sizes = np.sort(stats[stats[:, 4] >= SIDE, 2:4], axis=1)
    for i, size in enumerate(sizes):
        others = sizes[:i]
        ratio = np.minimum(size, others) / np.maximum(size, others)
        if (ratio >= 0.8).all(axis=1).any():
            return old
    return nearby


def centered_iou(a, b):
    """Align the centers of two tight component crops without resizing."""
    h, w = np.minimum(a.shape, b.shape)

    def center(c):
        y, x = (np.array(c.shape) - [h, w]) // 2
        return c[y : y + h, x : x + w]

    n = (center(a) & center(b)).sum()
    return n / (a.sum() + b.sum() - n)


def preserve_shapes(old, nearby):
    if np.array_equal(old, nearby):
        return old
    _, labels, stats, _ = cv.connectedComponentsWithStats(old.astype("B"))
    parts = []
    for j, (x, y, w, h, n) in enumerate(stats):
        if not j or n < SIDE:
            continue
        mask = labels[y : y + h, x : x + w] == j
        if h > w:
            mask = np.rot90(mask)
        for area, other in parts:
            if min(area, n) * 2 >= max(area, n) and centered_iou(mask, other) >= 0.5:
                return old
        parts.append((n, mask))
    return nearby


def evaluate(root, archive, seeds):
    training = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    shape = read(training[0]).shape[:2]
    for seed in seeds:
        net = train(map(read, training), seed)
        limit = calibrate(map(read, valid), net)
        yield f"{root.name} {seed} threshold {limit:.5f}"
        prior = [
            unpack(archive[root.name, seed, p.relative_to(root).as_posix()], shape)
            for p in test
        ]
        options = {
            "prior": prior,
            "peak": [],
            "nearby": [],
            "protected": [],
            "shape": [],
        }
        for path, old in zip(test, prior, strict=True):
            peak, nearby = review(path, old, net, limit)
            options["peak"].append(peak)
            options["nearby"].append(nearby)
            options["protected"].append(preserve_repeats(old, nearby))
            options["shape"].append(preserve_shapes(old, nearby))
        for key in ("peak", "nearby", "protected", "shape"):
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(test, prior, options[key], strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {seed} {key} changed {changed}"
        yield from report(root, seed, test, options)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    archive = load_prior(sys.argv[1])
    for root in map(Path, sys.argv[2:]):
        seeds = sorted(
            {s for product, s, _ in archive if product == root.name}, reverse=True
        )
        if not seeds:
            raise ValueError(f"No masks for {root.name}")
        for line in evaluate(root, archive, seeds):
            print(line, flush=True)
