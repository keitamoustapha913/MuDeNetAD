"""Learn relative lengths from healthy pairs of neural occupancy profiles."""

import numpy as np
import torch
from torch import nn

from .shared_dense_extent import highlight
from .shared_mobile_rays import extents


@torch.random.fork_rng(devices=[])
def rank(profiles, nt, seed):
    """The more occupied member of each healthy pair supplies the long example."""
    torch.manual_seed(seed)
    x = torch.tensor(profiles, dtype=torch.float)
    idx = x[:nt].sum(-1).argsort(1)
    y = torch.zeros((nt, 2), dtype=torch.long)
    y[torch.arange(nt), idx[:, 1]] = 1
    net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.SiLU(), nn.Linear(16, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(100):
        loss = nn.functional.cross_entropy(net(x[:nt]).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = net(x).detach().numpy()
    return out[:, :, 1] - out[:, :, 0]


def duplicate(margin, held):
    """Calibrate repeated short and repeated long predictions separately."""
    result = np.zeros(len(margin), int)
    for sign in (-1, 1):
        score = (margin * sign).min(1)
        result[score > max(0, score[:held].max())] = sign
    return result


def estimate(profile, d, sizes, radius, sign):
    widths = extents(profile, d, sizes, radius, 0)
    if widths is not None:
        return widths
    # When neither member reaches the shorter tip, recover both occupied prefixes.
    short = sizes[0] - np.diff(sizes)[0] / 3
    inferred = d[np.argmax(np.cumsum(profile - 0.5, axis=1), axis=1)] + radius // 2
    return np.where(inferred < short, inferred, sizes[int(sign > 0)])


def compare(profiles, angles, rows, d, sizes, radius, nt, held, prior, seed):
    learned = duplicate(rank(profiles, nt, seed), held)
    direct = duplicate(-rows[:, :2, 2], held)
    agree = np.where(learned == direct, learned, 0)
    for name, pred in [("direct", direct), ("rank", learned), ("both", agree)]:
        out = list(prior)
        for j, old in enumerate(prior):
            i = j + held
            if (
                old.any()
                or not pred[i]
                or not np.isfinite(rows[i]).all()
                or rows[i, 1, 0] <= 0
            ):
                continue
            widths = estimate(profiles[i], d, sizes, radius, pred[i])
            out[j] = highlight(old.shape, rows[i], angles[i], widths, sizes, radius)
        yield name, out
