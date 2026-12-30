"""Estimate the extent of missing color along a learned component axis."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

POLICIES = ("surplus", "full", "halves", "raw", "calibrated", "supported")


@torch.random.fork_rng(devices=[])
def learn_extent(profiles, seed, steps=400, *, calibrated=True):
    torch.manual_seed(seed)
    x = torch.tensor(profiles, dtype=torch.float32)
    size = x.shape[1]
    typical = (x.min(0) if calibrated else x.median(0)).values.clamp_min(1)

    def transform(v):
        return (0.75 - v).relu() if calibrated else v

    x = x / typical
    net = nn.Sequential(nn.Linear(size, 64), nn.SiLU(), nn.Linear(64, size))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    line = torch.arange(size)[None]
    for step in range(steps):
        z = x[torch.randint(len(x), (64,))]
        stop = torch.randint(size + 1, (64, 1))
        stop[:12] = size
        stop[12:20] = 0
        side = torch.rand(64, 1) < 0.5
        target = torch.where(side, line, size - 1 - line) < stop
        occlusion = abs(line - torch.randint(size, (64, 1))) < torch.randint(
            1, max(size // 5, 2), (64, 1)
        )
        keep = ~target | (occlusion & (torch.rand(64, 1) < 0.7))
        mod = torch.where(keep, z, z * torch.rand(64, 1) * 0.35)
        loss = F.binary_cross_entropy_with_logits(net(transform(mod)), target.float())
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(q):
        return net(transform(torch.from_numpy(q).float() / typical)).sigmoid().numpy()

    return pred


def predict(profiles, n, m, seed):
    h = n + m
    flags = profiles[h:] < 0.5 * profiles[:h].min(0)
    supported = flags.sum(1) >= 3
    full = np.broadcast_to(supported[:, None], flags.shape)
    halves = np.zeros_like(flags)
    for indices in np.array_split(np.arange(flags.shape[1]), 2):
        halves[:, indices] = flags[:, indices].any(1)[:, None] & supported[:, None]
    output = [full, halves]
    for calibrated in (False, True):
        scores = learn_extent(profiles[:n], seed, calibrated=calibrated)(profiles)
        limit = scores[:h].mean(1).max()
        active = scores[h:].mean(1) > limit
        output.append((scores[h:] > 0.5) & active[:, None])
    output.append((scores[h:] > 0.5) & supported[:, None])
    return np.stack(output, 1)


def compare(aligned, spread, n, m, seed):
    """Average channel range across each occupied row of the variant mask."""
    masks = np.zeros((len(aligned) - n - m, len(POLICIES) - 1, *spread.shape), bool)
    rows = spread.any(1)
    if rows.sum() < 3:
        return masks
    chroma = np.ptp(aligned.astype("f"), axis=3)
    profiles = (chroma[:, rows] * spread[rows]).sum(2) / spread[rows].sum(1)
    warnings = predict(profiles, n, m, seed)
    masks[:, :, rows] = warnings[..., None] & spread[rows]
    return masks
