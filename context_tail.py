"""Estimate which portion of a learned low-contrast extension is missing."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_cells import restore
from context_completion import support


def extension(tiles, threshold):
    body, full, _ = support(tiles, threshold)
    right = np.where(body)[1].max()
    mask = full.copy()
    mask[:, : right + 1] = False
    if not mask.any():
        raise ValueError("No visible extension")
    y, x = np.where(mask)
    return mask, slice(max(0, y.min() - 3), y.max() + 4), slice(x.min(), x.max() + 1)


def samples(tiles, region):
    _, y, x = region
    return torch.from_numpy(tiles[:, y, x].copy()).float().mean(-1) / 64 - 0.5


def erase(batch, offsets, remove=True):
    n, h, width = batch.shape
    shift = torch.randint(h // 3, h - h // 3 + 1, (n, 1, 1))
    row = (torch.arange(h)[None, :, None] + shift) % h
    fill = batch.gather(1, row.expand_as(batch))
    if remove:
        sides = torch.cat((batch[:, :2], batch[:, -2:]), 1)
        fill = sides.gather(1, torch.randint(4, batch.shape))
    target = torch.arange(width)[None, :] >= offsets[:, None]
    return torch.where(target[:, None], fill, batch), target.float()


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=400, remove=True, shared=False):
    torch.manual_seed(seed)
    _, h, w = bank.shape
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(h * w, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, w),
    )
    if shared:
        model = nn.Sequential(
            nn.Conv1d(h, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
            nn.Flatten(),
        )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (96,))]
        cut = torch.randint(w, (len(x),))
        cut[:32] = w
        z, target = erase(x, cut, remove)
        loss = F.binary_cross_entropy_with_logits(model(z), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def evidence(net, bank, region, cutoff):
    mask, y, x = region
    expected = torch.from_numpy(mask[y, x])
    bright = bank * 64 + 32 > cutoff
    absent = 1 - (bright & expected).sum(1) / expected.sum(0).clamp_min(1)
    estimate = net(bank).sigmoid()
    return (estimate * absent).sum(1).numpy(), estimate.numpy()


def visible(mask, cell, matrix):
    l, t, r, b = cell
    y, x = np.where(mask)
    u, v = cv.invertAffineTransform(matrix) @ np.array([x, y, np.ones_like(x)])
    return bool(((u >= 0) & (v >= 0) & (u < r - l - 1) & (v < b - t - 1)).all())


def predict(model, valid, test, sites, region, shape, cutoff):
    v_score, v_pred = evidence(model, valid, region, cutoff)
    scores, predictions = evidence(model, test, region, cutoff)
    limits = [float(v_pred.sum(1).max()), float(v_score.max())]
    mask, _, cols = region
    results = [{}, {}, {}]
    for i, (frame, cell, matrix) in enumerate(sites):
        plain = predictions[i].sum() > limits[0]
        confirmed = scores[i] > limits[1]
        if not (plain or confirmed):
            continue
        candidate = mask.copy()
        candidate[:, cols] &= predictions[i] > 0.5
        if not candidate.any():
            continue
        projected = restore(shape, cell, matrix, candidate)
        for out, keep in zip(
            results,
            [plain, confirmed, confirmed and visible(mask, cell, matrix)],
            strict=True,
        ):
            if keep:
                if frame not in out:
                    out[frame] = np.zeros(shape, bool)
                out[frame] |= projected
    return limits, results
