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


def fit_network(inputs, targets, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(inputs.shape[2], 24), nn.SiLU(), nn.Linear(24, 2))
        x = torch.tensor(inputs, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        mean = y.mean((0, 1))
        scale = y.std((0, 1)).clamp_min(1e-6)
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            loss = (net(x) - (y - mean) / scale).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(values):
        return (net(torch.tensor(values, dtype=torch.float32)) * scale + mean).numpy()

    return predict


def fit(frames, colors, width, n, seed):
    """Fit on the first n intact pairs and calibrate with all supplied healthy pairs."""
    x, y = examples(frames, colors, width)
    if n < 8 or len(x) <= n or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None

    def design(values):
        return np.concatenate([values, np.ones((*values.shape[:2], 1))], axis=2)

    coeff = np.linalg.lstsq(
        design(x[:n]).reshape(2 * n, -1), y[:n].reshape(2 * n, 2), rcond=None
    )[0]
    predictors = {
        "linear": lambda values: design(values) @ coeff,
        "neural": fit_network(x[:n], y[:n], seed),
    }
    limits = {
        name: np.abs(model(x) - y).max((0, 1)) for name, model in predictors.items()
    }

    def check(observed, directions):
        inputs, targets = examples(observed, directions, width)
        valid = np.isfinite(inputs).all((1, 2)) & np.isfinite(targets).all((1, 2))
        return {
            name: valid & (np.abs(model(inputs) - targets) <= limits[name]).all((1, 2))
            for name, model in predictors.items()
        }

    return check


def compatible(frames, colors, width, n, k, seed):
    """Require both measurements at both ends to pass healthy error limits."""
    check = fit(frames[:k], colors[:k], width, n, seed)
    return check(frames[k:], colors[k:]) if check else {}


def review(baseline, unresolved, accepted):
    """Only withdraw a provisional warning. Later damage checks still run."""
    maps = list(baseline)
    for i in np.flatnonzero(unresolved & accepted):
        maps[i] = np.zeros_like(maps[i])
    return maps
