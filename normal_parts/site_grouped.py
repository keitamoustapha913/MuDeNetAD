"""Learn which reference clues survive a shared local change."""

import numpy as np
import torch
from torch import nn

from .site_attention import differences


def edges(profile):
    h, w = profile.shape
    xy = np.indices((h, w)).reshape(2, -1).T
    delta = np.abs(xy[:, None] - xy) / np.array([h, w])
    size = np.linalg.norm(delta, axis=2, keepdims=True)
    return torch.cat([profile.features, torch.from_numpy(size).float()], -1)


def swaps(model, val, profile, seed, draws=8192, ellipse=False):
    """Keep the same two references when changing the query photo."""
    if len(val) < 2:
        raise ValueError("Need distinct healthy donors")
    v = (val - model.center) / model.scale
    rng = np.random.default_rng(seed + 1)

    def compare(a):
        return differences(a, model.bank, seed, draws) / profile.scale

    original = compare(v)
    other = compare(np.roll(v, len(v) // 2, axis=0))
    h, w = profile.shape
    y, x = np.indices((h, w)).reshape(2, -1)
    index = rng.integers(h * w, size=draws)
    # Offset the changed region while keeping the hidden cell inside.
    ry, rx = rng.uniform(1, 5, size=(2, draws, 1))
    dy, dx = rng.uniform(-0.6, 0.6, size=(2, draws, 1))
    u = (x - x[index, None]) / rx + dx
    t = (y - y[index, None]) / ry + dy
    mask = u * u + t * t <= 1 if ellipse else np.maximum(abs(u), abs(t)) <= 1
    return (
        torch.from_numpy(index),
        torch.from_numpy(np.where(mask, other, original)),
        torch.from_numpy(original[np.arange(draws), index]),
    )


def fit(groups, seed, steps=300, *, clean=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(10, 12), nn.SiLU(), nn.Linear(12, 1))
        data = [(edges(p), p.mask(), gram, samples) for p, gram, samples in groups]
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for i in range(steps):
            x, mask, gram, (idx, corrupted, target) = data[i % len(data)]
            logits = net(x).squeeze(-1)
            w = logits.masked_fill(mask, -torch.inf).softmax(1)
            if clean:
                loss = ((w @ gram - 2 * gram) * w).sum(1).mean()
            else:
                ids = torch.randint(len(idx), (1024,))
                pred = (w[idx[ids]] * corrupted[ids]).sum(1)
                loss = (pred - target[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def weights(profile, net, shuffle=False):
    logits = net(edges(profile)).squeeze(-1)
    if shuffle:
        logits = logits.roll(len(logits) // 2, 0)
    return (
        logits.masked_fill(profile.mask(), -torch.inf).softmax(1).numpy()
        / profile.scale
    )
