"""Learn an inventory of remaining regions after recurring patches are removed."""

import numpy as np
import torch
from torch import nn


def ranks(samples):
    areas = np.zeros((len(samples), 8))
    for i, (_, pieces) in enumerate(samples):
        for j, p in enumerate(pieces[:8]):
            areas[i, j] = p[0]
    return areas


def discover(areas):
    low, median, high = np.quantile(areas, [0.25, 0.5, 0.75], axis=0)
    reliable = np.logical_and.accumulate(high - low < median)
    gap = np.where(reliable[:-1], median[:-1] / median[1:].clip(1), 0)
    return int(gap.argmax() + 1) if gap.max() >= 2 else 0


def fields(images):
    from normal_parts.mobile_parts import gray_grid

    return np.stack([gray_grid(im) for im in images])


def labels(space, samples, shape, k):
    targets = np.zeros((len(samples), *shape), np.uint8)
    from cv2 import line

    scale = max(shape) / max(space.area.shape)
    for target, (_, parts) in zip(targets, samples, strict=True):
        for _, length, width, center, axis, _ in parts[:k]:
            a, b = np.rint(
                (center + np.array([-1, 1])[:, None] * axis * 0.45 * length) * scale
            ).astype(int)
            line(target, tuple(a), tuple(b), 1, max(1, round(width * scale * 0.5)))
    return targets


def windows(grids, r):
    w = 2 * r + 1
    view = np.lib.stride_tricks.sliding_window_view(
        np.pad(grids, ((0, 0), (r, r), (r, r)), mode="reflect"), (w, w), axis=(1, 2)
    )
    return view


@torch.random.fork_rng(devices=[])
def pixel_model(grids, labels, r, seed, steps=400):
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    groups = []
    view = windows(grids, r)
    for mask in [labels == 1, (labels == 0) & (grids > np.percentile(grids, 90))]:
        idx = np.where(mask)
        pick = gen.integers(len(idx[0]), size=20000)
        groups.append(torch.from_numpy(view[tuple(v[pick] for v in idx)]) / 127.5 - 1)
    bank = torch.cat(groups).flatten(1)
    model = nn.Sequential(
        nn.Linear(bank.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(bank), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(bank[ids]).flatten(), (ids < 20000).float()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def mass(model, grids, r, threshold):
    idx = np.where(grids > threshold)
    sums = np.zeros(len(grids))
    view = windows(grids, r)
    for start in range(0, len(idx[0]), 32768):
        row = tuple(i[start : start + 32768] for i in idx)
        x = torch.from_numpy(view[row]).flatten(1) / 127.5 - 1
        scores = model(x).flatten().sigmoid().numpy()
        sums += np.bincount(row[0], weights=scores, minlength=len(grids))
    return sums


def standardize(grids, space):
    import cv2 as cv

    region = (
        cv.resize(
            space.area.astype("uint8"),
            grids.shape[:0:-1],
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    lo, hi = np.percentile(grids[:, region], [50, 99], axis=1)
    out = (grids - lo[:, None, None]) * 200 / np.maximum(hi - lo, 1)[:, None, None]
    out[:, ~region] = 0
    return np.clip(out, 0, 255).astype("f")


def signals(grids, samples, space, radius, seed):
    areas = [ranks(s) for s in samples]
    k = discover(areas[0])
    if not k:
        return None
    target = labels(space, samples[0], grids[0].shape[1:], k)
    v, w = [a[:, k - 1] / np.median(areas[0][:, k - 1]) for a in areas[1:]]
    outputs = {"area": (v, w)}
    for mode, views in [
        ("raw", grids),
        ("adjusted", [standardize(g, space) for g in grids]),
    ]:
        net = pixel_model(views[0], target, radius, seed)
        cutoff = np.percentile(views[0], 90)
        counts = [(g > cutoff).sum((1, 2)) for g in views[1:]]
        typical = np.median(counts[0])
        if typical <= 0:
            raise ValueError("No bright candidates on validation images")
        outputs[mode + "_bright"] = (counts[0] / typical + v, counts[1] / typical + w)
        a, b = [mass(net, g, radius, cutoff) for g in views[1:]]
        outputs[mode] = (a, b)
        scale = np.median(a)
        if scale <= 0:
            raise ValueError("No evidence on normal validation images")
        outputs[mode + "_joint"] = (a / scale + v, b / scale + w)
    return k, outputs
