"""Estimate which patches were replaced using shared matching cost maps."""

import numpy as np
import torch
from torch import nn

from .bag_flow import Inventory

CHANNELS = (
    "fixed",
    "free_reuse_in",
    "free_reuse_out",
    "local_reuse_in",
    "local_reuse_out",
    "free_once_in",
    "free_once_out",
    "local_once_in",
    "local_once_out",
)


def replace(grids, seed):
    """Paste a rectangular region from a different location of the same photo."""
    rng = np.random.default_rng(seed)
    n, h, w, _ = grids.shape
    out = grids.copy()
    mask = np.zeros((n, h, w), dtype="f")
    for i, photo in enumerate(grids):
        a, b = rng.integers(2, 7, 2)
        y, x = rng.integers([h - a + 1, w - b + 1])
        choices = [
            (u, v)
            for u in range(h - a + 1)
            for v in range(w - b + 1)
            if abs(u - y) >= a or abs(v - x) >= b
        ]
        u, v = choices[rng.integers(len(choices))]
        out[i, y : y + a, x : x + b] = photo[u : u + a, v : v + b]
        mask[i, y : y + a, x : x + b] = 1
    return out, torch.from_numpy(mask)


def features(train, query):
    refs, controls, targets = train[:-160], train[-160:-96], train[-96:]
    changed, mask = replace(targets, 42)
    costs = Inventory.fit(refs).evaluate(np.concatenate([controls, changed, query]))
    raw = torch.from_numpy(np.stack([costs[k] for k in CHANNELS], axis=1)).float()
    base = raw[: len(controls)].mean(0).clamp_min(0.0001)
    x = torch.log1p(raw / base)
    energy = {
        k: costs[k][160:].mean((1, 2))
        for k in ("free_once_in", "free_reuse_in", "fixed")
    }
    return (x[len(controls) : 160], mask), x[160:], energy


def learn(sets, seed, channels, steps=400):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(channels, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(steps):
            x, y = sets[i % len(sets)]
            idx = torch.randint(len(y), (16,))
            logits = net(x[idx, :channels])[:, 0]
            target = y[idx]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target, weight=1 + 9 * target
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def score(net, query, n):
    logits = torch.cat(
        [net(batch[:, : net[0].in_channels])[:, 0] for batch in query.split(32)]
    )
    positive = nn.functional.softplus(logits)
    return positive[:n].flatten(1).amax(1).tolist(), positive[n:].numpy()
