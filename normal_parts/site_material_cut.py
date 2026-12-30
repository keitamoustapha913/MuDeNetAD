"""Estimate displacement of a learned material boundary from patch posteriors."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_boundary import splits
from .site_material_interleaving import classify

POLICIES = ("support", "size and confidence", "learned compatibility")


def profiles(batch, cell, a, b, cuts):
    """Normalize each side independently so that width cannot predict identity."""
    rows = (batch[..., [a, b]] * cell[None, :, :, None]).sum(2)
    rows /= cell.sum(1).clip(1)[:, None]
    start, end = np.flatnonzero(cell.any(1))[[0, -1]]

    def pool(x):
        return cv.resize(x, (2, 8), interpolation=cv.INTER_AREA).ravel()

    return torch.tensor(
        np.stack(
            [
                np.r_[
                    pool(x[start : max(c, start + 1)]), pool(x[min(c, end) : end + 1])
                ]
                for x, c in zip(rows, cuts, strict=True)
            ]
        ),
        dtype=torch.float32,
    )


@torch.random.fork_rng(devices=[])
def compatible(train, query, seed):
    """Contrast normal neighbors with repeated, swapped, mixed or faded sides."""
    first, second = train.chunk(2, 1)
    swapped = torch.cat((second, first), 1)
    negatives = [
        swapped,
        (train + swapped) / 2,
        first.repeat(1, 2),
        second.repeat(1, 2),
    ]
    for scale in (0.0, 0.5):
        negatives.extend(
            [
                torch.cat((first * scale, second), 1),
                torch.cat((first, second * scale), 1),
            ]
        )
    negative = torch.cat(negatives)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(train.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(120):
        loss = (
            nn.functional.softplus(-net(train)).mean()
            + nn.functional.softplus(net(negative)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(query).detach().numpy().ravel() > 0


def refine(predictions, native, grid, pairs, areas, seed=42):
    valid, test, train = predictions
    normal = np.concatenate((train, valid))
    updates = [[None, None] for _ in areas]
    for pair in pairs:
        centers = np.array([np.argwhere(grid[i]).mean(0) for i in pair])
        axis = np.abs(centers[1] - centers[0]).argmax()
        a, b = np.asarray(pair)[centers[:, axis].argsort()]
        cell = grid[[a, b]].any(0).swapaxes(0, axis)
        ref, fit, size = splits(normal.swapaxes(1, axis + 1), cell, a, b)
        if fit.min() <= 0.5 or not size.min():
            continue
        low, high = ref.min(), ref.max()
        cuts, quality, smaller = splits(test.swapaxes(1, axis + 1), cell, a, b)
        learned = compatible(
            profiles(
                normal.swapaxes(1, axis + 1)[: len(train)],
                cell,
                a,
                b,
                ref[: len(train)],
            ),
            profiles(test.swapaxes(1, axis + 1), cell, a, b, cuts),
            seed,
        )
        # Keep the former size and confidence rules as an ablation.
        eligible = (
            ((cuts < low) | (cuts > high))
            & (smaller >= size.min() / 2)
            & (quality >= fit.min() - np.ptp(fit))
        )
        pos = np.arange(native.shape[axis + 1]) // 8
        pos = pos[:, None] if axis == 0 else pos[None, :]
        for i in np.flatnonzero((learned | eligible) & ((cuts < low) | (cuts > high))):
            cut = cuts[i]
            region = native[a if cut < low else b]
            if areas[i] != region.sum():
                continue
            edge = np.clip(cut, low, high)
            mask = region & ((pos < cut) != (pos < edge))
            if mask.any():
                updates[i] = [mask if ok else None for ok in (eligible[i], learned[i])]
    return updates


def inspect(prepared, areas, seed):
    if prepared is None:
        return None
    native, pairs, grid, bank, query, n, _ = prepared
    if not np.isin(areas, native.sum((1, 2))).any():
        return None
    predictions = classify((bank, query[:n], query[n:]), grid, seed, include_train=True)
    if predictions is None:
        return None
    return refine(predictions, native, grid, pairs, areas, seed)
