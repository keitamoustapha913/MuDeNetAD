"""Self-supervised identity retrieval and set assignment for automatically proposed regions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_set_completion as sc
from .data import read
from .site_set_completion_check import metrics


def parts(group, image):
    small, labels, ids = group.regions(image)
    crops = []
    for i in ids:
        x, y, w, h = cv.boundingRect(np.uint8(labels == i))
        rgb = small[y : y + h, x : x + w]
        inside = labels[y : y + h, x : x + w] == i
        tile = np.zeros((max(w, h), max(w, h), 4), np.uint8)
        sy, sx = (len(tile) - h) // 2, (len(tile) - w) // 2
        tile[sy : sy + h, sx : sx + w, :3] = rgb * inside[..., None]
        tile[sy : sy + h, sx : sx + w, 3] = inside * 255
        crops.append(cv.resize(tile, (24, 24), interpolation=cv.INTER_AREA))
    remap = np.zeros(labels.max() + 1, dtype=np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    return np.array(crops, dtype=np.uint8).reshape(-1, 24, 24, 4), remap[labels]


def load_parts(root):
    train, val, test = [
        sorted(root.glob(p))
        for p in ("train/good/*.png", "validation/good/*.png", "test/*/*.png")
    ]
    sample = [read(p) for p in train[::12]]
    group = sc.discover_sample(sample)
    if group is None:
        raise ValueError(f"No repeatable regions in {root}")

    def extract(paths, keep):
        crops, masks = [], []
        for path in paths:
            tile, ids = parts(group, read(path))
            crops.append(tile)
            if keep:
                masks.append(ids.astype("B") if len(tile) == group.count else None)
        return crops, masks

    return group, extract(train, False)[0], extract(val, False)[0], extract(test, True)


def tensor(crops):
    return torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous().float() / 255


def warp(x, angle, shift):
    a, b = angle.cos(), angle.sin()
    transform = torch.stack([a, -b, shift[:, 0], b, a, shift[:, 1]], 1).reshape(
        -1, 2, 3
    )
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.random.fork_rng(devices=[])
def train_encoder(sources, seed, steps=250):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(4, 16, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, 1, 1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 24),
    )
    banks = [tensor(np.concatenate(crops)) for crops in sources]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(steps):
        bank = banks[i % len(banks)]
        x = bank[torch.randint(len(bank), (32,))]
        y = warp(x, torch.rand(32) * 2 * torch.pi, torch.rand(32, 2) * 0.24 - 0.12)
        a, b = F.normalize(net(torch.cat([x, y])), dim=1).chunk(2)
        logits = a @ b.T / 0.04
        ids = torch.arange(len(x))
        loss = (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def embed(crops, net, changed=False):
    x = tensor(crops)
    if changed:
        x = warp(
            x,
            torch.full((len(x),), 1.2),
            torch.tensor([[0.08, -0.08]]).expand(len(x), 2),
        )
    if net is None:
        z = F.avg_pool2d(x, 3).flatten(1)
    else:
        z = torch.cat([net(piece) for piece in x.split(128)])
    return F.normalize(z, dim=1).numpy()


def retrieval(group, val, net):
    crops = np.stack([x for x in val if len(x) == group.count])
    flat = np.concatenate(crops)
    a, b = [
        embed(flat, net, changed).reshape(len(crops), group.count, -1)
        for changed in (False, True)
    ]
    return ((b @ a.transpose(0, 2, 1)).argmax(2) == np.arange(group.count)).mean()


def distances(bank, query):
    """Compare independent neighbors with one-to-one assignments to a healthy set."""
    result = []
    mean = bank.mean(1)
    for x in query:
        nearest = np.argsort(np.linalg.norm(mean - x.mean(0), axis=1))[:16]
        costs = (1 - x @ bank[nearest].transpose(0, 2, 1)).clip(0)
        aligned = np.stack([m[linear_sum_assignment(m)] for m in costs])
        best = aligned.sum(1).argmin()
        independent = (1 - x @ bank.reshape(-1, bank.shape[-1]).T).clip(0).min(1)
        result.append(np.stack([independent, costs.min(2).min(0), aligned[best]]))
    return np.stack(result)


def best_outline(ids, target):
    """Diagnostic upper bound on Dice for any subset of disjoint proposals."""
    area = np.bincount(ids.ravel())[1:]
    hits = np.bincount(ids[target], minlength=len(area) + 1)[1:]
    order = np.argsort(-hits / area.clip(1))
    dice = 2 * hits[order].cumsum() / (target.sum() + area[order].cumsum()).clip(1)
    return dice.max(initial=0)


def ceiling(collection, truth):
    """Use annotations only to measure the best possible per-photo outline."""
    group, _, _, (test, segments) = collection
    result = np.zeros(len(test))
    for i, (tiles, mask, target) in enumerate(zip(test, segments, truth, strict=True)):
        if target is not None and len(tiles) == group.count:
            ids = cv.resize(mask, target.shape[::-1], interpolation=cv.INTER_NEAREST)
            result[i] = best_outline(ids, target)
    return result


def predict(collection, net):
    group, train, val, (test, _) = collection
    k = group.count

    def complete(crops):
        return np.array([i for i, x in enumerate(crops) if len(x) == k], dtype=int)

    def vectors(crops):
        tiles = np.concatenate([crops[i] for i in complete(crops)])
        return embed(tiles, net).reshape(len(tiles) // k, k, -1)

    bank = vectors(train)
    limit = distances(bank, vectors(val)).max((0, 2))
    hits = distances(bank, vectors(test)) > limit[None, :, None]
    alarms = np.zeros((len(test), 3, k + 1), bool)
    alarms[complete(test), :, 1:] = hits
    return alarms


def evaluate(collection, net, truth, shape):
    alarms = predict(collection, net)
    segments = collection[-1][1]
    k = collection[0].count
    rows = []
    for a, mask, target in zip(alarms, segments, truth, strict=True):
        row = np.zeros((3, 3), dtype=np.int64)
        if target is not None:
            row[:, 1] = target.sum()
        if a.any():
            ids = cv.resize(mask, shape[::-1], interpolation=cv.INTER_NEAREST)
            row[:, 0] = a @ np.bincount(ids.ravel(), minlength=k + 1)
            if target is not None:
                row[:, 2] = a @ np.bincount(ids[target], minlength=k + 1)
        rows.append(row)
    return np.stack(rows)


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    collections = {r: load_parts(r) for r in roots}
    results = {seed: [] for seed in (None, 42, 7)}
    labels = []
    for r in roots:
        group, _, val, _ = collections[r]
        paths = sorted(r.glob("test/*/*.png"))
        categories = [p.parent.name for p in paths]
        labels.extend(categories)
        shape = read(paths[0]).shape[:2]
        truth = [
            None if p.parent.name == "good" else load_mask(r, p.parent.name, p, shape)
            for p in paths
        ]
        sources = [collections[q][1] for q in roots if q != r]
        upper = ceiling(collections[r], truth)
        for label in ("logical_anomalies", "structural_anomalies"):
            subset = upper[np.asarray(categories) == label]
            print(r.name, label, "ceiling", subset.mean(), np.count_nonzero(subset))
        for seed, collected in results.items():
            net = None if seed is None else train_encoder(sources, seed)
            accuracy = retrieval(group, val, net)
            rows = evaluate(collections[r], net, truth, shape)
            collected.append(rows)
            print(
                r.name,
                seed,
                "retrieval",
                accuracy,
                metrics(rows, categories),
                flush=True,
            )
    for seed, rows in results.items():
        print("all", seed, metrics(np.concatenate(rows), labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
