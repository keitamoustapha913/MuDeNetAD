"""Recognize two exposed ends and infer which attachment is missing."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense, extent_sets, site_direction, site_rod
from .site_color_review import area_budget

METHODS = ("margin", "both_ends", "mean_end", "ranked_end")


def segments(rows, radius, length, sizes):
    n, b, x, y, a, _ = rows.T
    keep = (
        (abs(n[:, None] + length - sizes).min(1) < radius)
        & (b > 0.5 * radius)
        & (b < 1.5 * radius)
    )
    offset = np.column_stack([np.cos(a), np.sin(a)]) * n[:, None] / 2
    centers = np.column_stack([x, y])
    pairs = np.stack([centers - offset, centers + offset], 1)[keep]
    if not len(pairs):
        return []

    def gap(other):
        return np.linalg.norm(pairs[:, None] - other[None, :], axis=3).max(2)

    agree = np.minimum(gap(pairs), gap(pairs[:, ::-1])) < radius / 2
    out = []
    while agree.sum(1).max() >= 3:
        best = agree.sum(1).argmax()
        group = agree[best].copy()
        out.append(pairs[best])
        agree[group] = False
        agree[:, group] = False
    return out


def windows(im, pair, r):
    return site_rod.views(im, pair, [-r, -r], r)


def spectrum(views, r):
    half = round(0.4 * r)
    x = views[..., r - half : r + half + 1, r : round(2.8 * r)].astype("f")
    low = np.stack([cv.blur(k, (7, 1)) for k in x.reshape(-1, *x.shape[-2:])])
    return abs(np.fft.rfft(x - low.reshape(x.shape), 64, axis=-1)).mean(-2)


def features(views, r, peak, inner, outer):
    power = spectrum(views, r)[:, :, peak - 2 : peak + 3].max(2)

    def excess(stop, threshold):
        return (
            np.maximum(views[:, :, :, :stop].astype("f") - threshold, 0)
            .mean((2, 3))
            .max(1)
        )

    return np.log1p(
        np.stack([power.min(1), excess(2 * r, inner), excess(round(0.9 * r), outer)], 1)
    ).astype("f")


def fit(free, negative, params, seed):
    rng = np.random.default_rng(seed)
    paired = free[rng.integers(len(free), size=(600, 2))]
    groups = [features(v, *params) for v in (paired, negative)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 8), nn.SiLU(), nn.Linear(8, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.02)
        target = torch.arange(128).lt(64).float()
        for _ in range(300):
            batch = torch.from_numpy(
                np.concatenate([x[rng.integers(len(x), size=64)] for x in groups])
            )
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch).flatten(), target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def scores(nets, params, views):
    x = torch.from_numpy(features(views, *params))
    return np.stack([net(x).numpy().ravel() for net in nets]).mean(0)


def learn(train, val, seed):
    rows = [extent_sets.proposals(im) for im in train]
    sizes = extent_sets.modes(rows[::8])
    if len(sizes) != 2:
        return None
    r = 2 * int(np.ceil(min(sizes) / 12))
    if r < 12:
        return None
    pairs = [
        (im, p)
        for im in train[::3]
        if (pts := extent_dense.teachers(im, sizes)) is not None
        for p in pts
        if np.linalg.norm(p[0] - p[1]) > r
    ]
    checks = site_rod.examples(val, sizes, r)
    if min(len(pairs), len(checks)) < 16:
        return None
    bank = np.stack([site_rod.views(im, p, [0, 0], r) for im, p in pairs])
    direction = site_direction.Direction.build(bank, np.stack(checks), seed)
    if direction is None:
        return None
    normal = np.stack([windows(im, p, r) for im, p in pairs])
    peak = int(np.median(spectrum(normal[:, 1], r), 0).argmax())
    if not 2 <= peak <= 30:
        return None
    inner = np.percentile(bank[:, 0, :, :r], 75)
    outer = np.percentile(normal[:, 1, :, : round(0.9 * r)], 95)
    params = (r, peak, inner, outer)

    def proposals(images, records):
        return [
            windows(im, p, r)
            for im, row in zip(images, records, strict=True)
            for p in segments(row, r, direction.length, sizes)
        ]

    observed = proposals(train, rows)
    if not observed:
        return None
    negative = np.vstack([normal, np.stack(observed)])
    nets = [fit(normal[:, 1], negative, params, seed + j) for j in range(4)]
    calibration = observed + proposals(val, map(extent_sets.proposals, val))
    cutoff = scores(nets, params, np.stack(calibration)).max()
    return sizes, direction, nets, params, cutoff


def match(im, model):
    sizes, direction, nets, params, cutoff = model
    r = direction.radius
    pairs = segments(extent_sets.proposals(im), r, direction.length, sizes)
    if not pairs:
        return None
    views = np.stack([windows(im, p, r) for p in pairs])
    values = scores(nets, params, views)
    k = values.argmax()
    if values[k] <= cutoff:
        return None
    strips = site_direction.profiles(views[k : k + 1], np.full((1, 2), r + 1))
    mean = strips.mean((0, 3))[0]
    rank = site_direction.rank(direction.net, strips)[0]
    return pairs[k], mean, rank


def predict(im, model):
    result = match(im, model)
    if result is None:
        return {}
    pair, mean, rank = result
    direction = model[1]
    r = direction.radius
    blank = np.zeros(im.shape[:2], bool)
    masks = [
        site_direction.project(blank, pair, j, 0, direction.length, r) for j in range(2)
    ]
    both = masks[0] | masks[1]

    def choose(x):
        return both if x[0] == x[1] else masks[x.argmax()]

    return {"both_ends": both, "mean_end": choose(mean), "ranked_end": choose(rank)}


def extend(root, previous, inventory, initial):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["margin"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not inventory:
        return result
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    for s, (_, span) in inventory.items():
        model = learn(train, val, s)
        if model is None:
            continue
        records = result[s]
        budget = area_budget(span)
        for i, (path, row, old) in enumerate(
            zip(paths, records["margin"], initial[s]["spread"], strict=True)
        ):
            if not 0 < row[2] <= budget or row[2] != old[2]:
                continue
            image = read(path)
            masks = predict(image, model)
            if masks:
                target = (
                    np.zeros(image.shape[:2], bool)
                    if row[0]
                    else load_mask(root, path.parent.name, path, image.shape[:2])
                )
                for key, mask in masks.items():
                    records[key][i] = (
                        *row[:2],
                        mask.sum(),
                        row[3],
                        (mask & target).sum(),
                    )
    return result
