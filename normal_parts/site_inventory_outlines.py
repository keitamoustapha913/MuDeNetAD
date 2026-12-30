"""Trim regional warnings using prediction errors and synthetic edit supervision."""

import cv2 as cv
import numpy as np
import torch

from . import site_region_prediction as regions
from . import site_transfer_residual as residual


def make_edits(train, labels, seed):
    """Rotate the batch order so each held photo receives all three edit types."""
    if len(train) <= 48:
        raise ValueError("Need training examples before the 48 edit sources")
    clean = train[-48:].reshape(-1, 32, 32, 6)
    batch = np.concatenate([np.roll(clean, i, axis=0) for i in range(3)])
    altered, masks = residual.edits(batch, 113)
    z, pred = regions.territory_fit(
        train[:-48], altered.reshape(-1, 1024, 6), labels, seed
    )
    return z - pred, masks


def outline_inputs(diff):
    energy = torch.from_numpy(np.abs(diff).reshape(-1, 32, 32, 6)).permute(0, 3, 1, 2)
    return torch.cat([energy, energy.norm(dim=1, keepdim=True)], 1).log1p()


def fit_outline(diff, masks, seed, steps=160):
    x = outline_inputs(diff)
    y = torch.from_numpy(masks).float()
    return residual.fit([(x, y)], seed, steps)


def estimate_level(diff, y):
    energy = np.linalg.norm(diff, axis=2)
    energy = energy / energy.max(1, keepdims=True).clip(0.001)
    target = y.reshape(len(y), -1)
    levels = np.arange(1, 20) / 20
    all_masks = energy[:, None] > levels[None, :, None]
    inter = (all_masks & target[:, None]).sum(2)
    dice = 2 * inter / (all_masks.sum(2) + target.sum(1, keepdims=True)).clip(1)
    return levels[dice.mean(0).argmax()], levels[
        (2 * inter.sum(0) / (all_masks.sum((0, 2)) + target.sum()).clip(1)).argmax()
    ]


def trim(mask, energy, fraction):
    """Only peaks inside the candidate region set the relative cutoff."""
    score = np.stack([cv.resize(e, mask.shape[:0:-1]) for e in energy])
    peak = (score * mask).max((1, 2), keepdims=True)
    return mask & (score >= fraction * peak)


POLICIES = (
    "unchanged",
    "error",
    "mean",
    "pooled",
    "cnn15",
    "cnn30",
    "cnn50",
    "union",
    "weighted",
    "conservative",
)


def compare(mask, diff, train, labels, seed):
    """Return one mask per policy for each query, in POLICIES order."""
    edits = make_edits(train, labels, seed)
    model = fit_outline(*edits, seed)
    levels = estimate_level(*edits)
    raw = np.linalg.norm(diff, axis=2).reshape(-1, 32, 32)
    logits = residual.score(model, outline_inputs(diff))
    prob = torch.from_numpy(logits).sigmoid().numpy()
    direct = [trim(mask, raw, f) for f in (0.15, *levels)]
    learned = [trim(mask, prob, f) for f in (0.15, 0.3, 0.5)]
    return np.stack(
        [
            mask,
            *direct,
            *learned,
            direct[0] | learned[-1],
            trim(mask, raw * (1 + prob), 0.1),
            direct[0] | learned[0],
        ],
        1,
    )
