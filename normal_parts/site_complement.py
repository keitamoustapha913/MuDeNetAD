"""Learn quantities that balance across complementary subsets of a healthy photo."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc
from .data import read
from .site_grid_resolution import read_grids


def prepare_density(train, query):
    center = train.mean((0, 1, 2), dtype=np.float64).astype("f")
    scale = train.std((0, 1, 2), dtype=np.float64).clip(8).astype("f")

    def convert(x):
        return torch.from_numpy((x - center) / scale).permute(0, 3, 1, 2).contiguous()

    return convert(train), convert(query)


def paired(field, side):
    tiles = F.adaptive_avg_pool2d(field, (side, side)).flatten(2)
    mask = torch.rand(1, 1, side * side) > 0.5
    return (tiles * mask).sum(2), (tiles * ~mask).sum(2)


def contrast(x, y):
    a = x - x.mean(0)
    b = y - y.mean(0)
    a = F.normalize(a, dim=0, eps=1e-4)
    b = F.normalize(b, dim=0, eps=1e-4)
    cross = a.T @ b
    return (cross.diag() + 1).square().mean() + 0.1 * (
        cross - torch.diag(cross.diag())
    ).square().mean()


@torch.random.fork_rng(devices=[])
def fit_density(x, seed, steps=250, *, visible=False, shuffled=False, disjoint=False):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 2, 2) if disjoint else nn.Conv2d(3, 8, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 2, 2) if disjoint else nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 4, 1) if disjoint else nn.Conv2d(12, 4, 3, 1, 1),
    )
    if visible:
        model.append(nn.Softplus())
        background = x[::4].median(0, keepdim=True).values
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for i in range(steps):
        ids = torch.randint(len(x), (16,))
        if visible:
            all_fields = model(torch.cat([x[ids], background]))
            field = all_fields[:-1]
        else:
            field = model(x[ids])
        a, b = paired(field, (4, 8, 16)[i % 3])
        loss = contrast(a, b.roll(1, 0) if shuffled else b)
        if visible:
            amount = field.mean((2, 3))
            base = all_fields[-1].mean((1, 2))
            avg = amount.mean(0).clamp_min(1e-4)
            loss = (
                loss
                + (base / avg).square().mean()
                + 10 * ((amount / avg - 1) ** 2).mean()
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def response(model, x):
    return torch.cat([model(piece) for piece in x.split(16)]).numpy()


def evidence(train, q):
    mu = train.mean(0)
    shift = q - mu
    scale = train.mean((2, 3)).std(0).clip(1e-6)
    delta = shift.mean((2, 3)) / scale
    score = np.linalg.norm(delta, axis=1)
    return score


def balance_ratio(fields, side=8):
    """Total variance relative to independently drawing each spatial tile."""
    tiles = F.adaptive_avg_pool2d(torch.from_numpy(fields), (side, side)).flatten(2)
    observed = tiles.sum(2).var(0)
    independent = tiles.var(0).sum(1)
    return (observed / independent.clamp_min(1e-12)).numpy()


def mosaic(x, side=8):
    """Permute validation photos separately for each tile, keeping locations fixed."""
    n, c, h, w = x.shape
    if h % side or w % side:
        raise ValueError("Tile count must divide both image dimensions")
    tiles = x.reshape(n, c, side, h // side, side, w // side)
    mixed = torch.empty_like(tiles)
    rng = np.random.default_rng(42)
    for i in range(side):
        for j in range(side):
            mixed[:, :, i, :, j] = tiles[rng.permutation(n), :, i, :, j]
    return mixed.reshape_as(x)


def auc(scores, positive):
    n = positive.sum()
    return (rankdata(scores)[positive].sum() - n * (n + 1) / 2) / (
        n * (len(scores) - n)
    )


def audit_density(train, q, n, labels):
    scores = evidence(train, q)
    output = []
    for category in ("logical_anomalies", "structural_anomalies"):
        idx = np.isin(labels, ["good", category])
        hit = np.array(labels)[idx] == category
        values = scores[n:][idx]
        output.extend(
            [round(auc(values, hit) * 100, 1), sum(values[hit] > scores[:n].max())]
        )
    return output + [sum(scores[n:][np.array(labels) == "good"] > scores[:n].max())]


def density_masks(train, q, n):
    total = evidence(train, q)
    active = total[n:] > total[:n].max()
    variation = train.std(0).sum(0)
    support = variation > variation.mean()
    full = active[:, None, None] & support
    levels = []
    for width in (2, 4, 8, 16):

        def pool(x, width=width):
            return np.stack(
                [cv.blur(image.transpose(1, 2, 0), (width, width)) for image in x]
            )

        refs = pool(train)
        mu = refs.mean(0)
        sigma = refs.std(0)
        z = (pool(q) - mu) / np.maximum(sigma, 0.1 * sigma.mean((0, 1)) + 1e-6)
        levels.append(np.linalg.norm(z, axis=-1))
    fields = np.stack(levels, 1)
    normalized = fields / fields[:n].max((0, 2, 3), keepdims=True).clip(1e-6)
    strongest = normalized[n:].max(1)
    seed = strongest > 1
    grown = tr.expand(strongest - 0.5, seed)
    return np.stack(
        [
            full,
            seed,
            grown,
            full | grown,
            np.where(grown.any((1, 2), keepdims=True), grown, full),
        ],
        1,
    )


def combine(base, x, y):
    """Compare local evidence from the two complementary training objectives."""
    agree = (x & y).any((1, 2), keepdims=True)
    union = x | y
    return np.stack(
        [
            base,
            base | x,
            base | y,
            base | (union & agree),
            base | (x & y),
            np.where(base.any((1, 2), keepdims=True), base, union & agree),
        ],
        1,
    )


def counts(predictions, paths, truth, shape):
    size, targets = rc.areas(truth, shape)
    masks = predictions.reshape(len(paths), predictions.shape[1], -1)
    row = np.stack(
        [
            masks @ size,
            np.broadcast_to(targets.sum(1, keepdims=True), masks.shape[:2]),
            (masks * targets[:, None]).sum(2),
        ],
        2,
    )
    categories = [p.parent.name for p in paths]
    return row, categories


def run(roots, blend=False):
    results = {}
    if blend:
        from .site_grid_resolution import inventory_scores, peak

        if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
            raise ValueError("Blending requires five distinct collections")
        patches = inventory_scores(roots)
        print(
            "Blend: patch, add balance, add visible, agreement, intersection, fallback"
        )
    print("Order: total, local peak, local grown, union, local with total fallback")
    for root in roots:
        train, val, test = read_grids(root)
        x, q = prepare_density(train, np.concatenate([val, test]))
        paths = sorted(root.glob("test/*/*.png"))
        shape = read(paths[0]).shape[:2]
        truth = [
            None
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
            for p in paths
        ]
        local = {}
        mixed = mosaic(q[: len(val)])
        for mode in ("random", "balance", "visible", "shuffled", "disjoint"):
            for seed in (42, 7):
                model = fit_density(
                    x,
                    seed,
                    steps=0 if mode == "random" else 250,
                    visible=mode == "visible",
                    shuffled=mode == "shuffled",
                    disjoint=mode == "disjoint",
                )
                bank, query = response(model, x), response(model, q)
                predictions = density_masks(bank, query, len(val))
                rows, labels = counts(predictions, paths, truth, shape)
                if blend and mode in ("balance", "visible"):
                    local[mode, seed] = predictions[:, 2]
                print(
                    root.name,
                    mode,
                    seed,
                    balance_ratio(query[: len(val)]),
                    balance_ratio(response(model, mixed)),
                    audit_density(bank, query, len(val), labels),
                    rc.metrics(rows, labels),
                    flush=True,
                )
                results.setdefault((mode, seed), []).append((rows, labels))
        if blend:
            for seed in (42, 7):
                base = peak(patches[seed, root], len(val))
                masks = combine(base, local["balance", seed], local["visible", seed])
                rows, labels = counts(masks, paths, truth, shape)
                print(root.name, seed, "blend", rc.metrics(rows, labels), flush=True)
                results.setdefault(("blend", seed), []).append((rows, labels))
    for key, parts in results.items():
        rows = np.concatenate([a for a, _ in parts])
        labels = [label for _, group in parts for label in group]
        print(key, rc.metrics(rows, labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--blend", action="store_true")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = parser.parse_args()
    run(args.roots, args.blend)
