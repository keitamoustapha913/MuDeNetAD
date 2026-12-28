"""Recheck unresolved pair warnings by predicting each end from its partner."""

import numpy as np
import torch
from torch import nn


def examples(frames, colors, width):
    """Hide the target's attachment and height. Keep both local pose estimates."""
    offset = frames[:, :, 1] - frames[:, :, 2]
    targets = np.stack([frames[:, :, 4] * 10 * width, offset], axis=2)
    pose = frames[:, :, [3, 5]]
    inputs = np.concatenate(
        [
            np.repeat(colors[:, None], 2, axis=1),
            offset[:, ::-1, None] / (5 * width),
            pose,
            pose[:, ::-1],
        ],
        axis=2,
    )
    return inputs, targets


def predict(inputs, targets, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(inputs.shape[2], 24), nn.SiLU(), nn.Linear(24, 2))
        x = torch.tensor(inputs, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        mean = y.mean((0, 1))
        scale = y.std((0, 1)).clamp_min(1e-6)
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            loss = (net(x[: len(y)]) - (y - mean) / scale).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (net(x) * scale + mean).numpy()


def compatible(frames, colors, width, n, k, seed):
    """Require both measurements at both ends to pass healthy error limits."""
    x, y = examples(frames, colors, width)
    valid = np.isfinite(x).all((1, 2)) & np.isfinite(y).all((1, 2))
    if n < 8 or k <= n or not valid[:k].all():
        return {}
    design = np.concatenate([x, np.ones((*x.shape[:2], 1))], axis=2)
    coeff = np.linalg.lstsq(
        design[:n].reshape(2 * n, -1), y[:n].reshape(2 * n, 2), rcond=None
    )[0]
    results = {}
    for name, pred in [
        ("linear", design @ coeff),
        ("neural", predict(x, y[:n], seed)),
    ]:
        errors = np.abs(pred - y).max(1)
        results[name] = valid[k:] & (errors[k:] <= errors[:k].max(0)).all(1)
    return results


def review(baseline, unresolved, accepted):
    """Only withdraw a provisional warning. Later damage checks still run."""
    maps = list(baseline)
    for i in np.flatnonzero(unresolved & accepted):
        maps[i] = np.zeros_like(maps[i])
    return maps
