"""Fit outlines from synthetic training edits without changing the anomaly scores."""

import torch
from torch import nn

from .shared_tally_gate import limit, scale_maps


def shape_features(x):
    z = x.log()
    peak = z.amax((1, 2), keepdim=True)
    mid = z.flatten(1).median(1).values[:, None, None]
    context = [
        nn.functional.avg_pool2d(z[:, None], k, 1, k // 2, count_include_pad=False)[
            :, 0
        ]
        for k in (3, 7)
    ]
    return torch.stack([z, z - peak, z - mid, *context], -1)


def decode(synthetic, truth, query, seed):
    x = shape_features(synthetic)
    y = (truth > 0).view_as(synthetic).float()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(240):
            idx = torch.randint(len(y), (24,))
            p = net(x[idx]).squeeze(-1).sigmoid()
            hit = (p * y[idx]).sum((1, 2))
            loss = 1 - (2 * hit / (p + y[idx]).sum((1, 2))).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return net(shape_features(query)).squeeze(-1) > 0


def compare(raw, edits, truth, n, seed):
    # Apply the same 32 training references to both real and synthetic photos.
    x = scale_maps(raw, 32)[32:]
    synthetic = scale_maps(torch.cat([raw[:32], edits]), 32)[32:]
    peak = x.flatten(1).amax(1)
    mass = x.flatten(1).topk(16).values.log().mean(1)
    scores = {"peak": peak, "mass": mass}
    q = x[n:]
    maximum = q.amax((1, 2), keepdim=True)
    outlines = {
        "fixed": q > limit(peak[:n]) * 0.25,
        "relative": q > maximum * 0.25,
        "learned": decode(synthetic, truth, q, seed) | (q == maximum),
    }
    for alarm, score in scores.items():
        alert = score[n:] > limit(score[:n])
        for method, proposal in outlines.items():
            yield (
                alarm + "_" + method,
                score[n:],
                (q, proposal, proposal & alert[:, None, None]),
            )
