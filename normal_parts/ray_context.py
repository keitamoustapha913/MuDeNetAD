"""Ask whether other landmarks predict a hidden role beyond its location."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def inputs(points, labels, context):
    # Exclude each query from its own context.
    others = labels.sum(1, keepdim=True) - labels
    if not context:
        others = torch.zeros_like(labels)
    return torch.cat((points, others.unsqueeze(-1)), -1)


def compare(train, held, seed, steps=300):
    """Compare per-photo log and Brier losses on unseen normal images."""
    x, y = train
    u, v = held
    mean, scale = x.mean((0, 1)), x.std((0, 1)).clamp_min(1)
    x, u = (x - mean) / scale, (u - mean) / scale
    losses, brier = [], []
    for context in (False, True):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.02)
            features = inputs(x, y, context)
            for _ in range(steps):
                loss = F.binary_cross_entropy_with_logits(net(features).squeeze(-1), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                logits = net(inputs(u, v, context)).squeeze(-1)
                brier.append((logits.sigmoid() - v).square().mean(1).tolist())
                losses.append(
                    F.binary_cross_entropy_with_logits(logits, v, reduction="none")
                    .mean(1)
                    .tolist()
                )
    return losses, brier


def supported(losses):
    gain = np.subtract(*losses)
    return bool(gain.mean() > 2 * gain.std(ddof=1) / np.sqrt(len(gain)))
