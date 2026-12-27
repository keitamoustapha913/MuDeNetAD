"""Learn a color response whose area repeats across normal sites."""

import numpy as np
import torch
from torch import nn

from .landmark_support import field
from .mass_count import fit_counts
from .site_set import Occupancy, measure, partition, samples


def histogram(images, labels):
    sites = labels.max()
    offsets = (labels.ravel() - 1) * 4096

    def encode(im):
        b, g, r = (im.reshape(-1, 3).astype(int) >> 4).T
        ids = offsets + (b * 16 + g) * 16 + r
        return np.bincount(ids, minlength=sites * 4096).reshape(sites, -1)

    rows = np.concatenate([encode(im) for im in images])
    used = rows.any(0)
    colors = np.stack(np.unravel_index(np.flatnonzero(used), (16,) * 3), 1) * 16 + 8
    return torch.tensor(rows[:, used], dtype=torch.float32), torch.tensor(
        colors, dtype=torch.float32
    ) / 127.5 - 1


def fit_table(images, labels, seed, regularize, chroma=False):
    hist, palette = histogram(images[:, ::2, ::2], labels[::2, ::2])
    pos, neg = [
        torch.tensor(x, dtype=torch.float32) / 127.5 - 1 for x in samples(images)
    ]

    def encode(x):
        return x - x.mean(1, keepdim=True) if chroma else x

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for i in range(500):
            a, b = torch.randint(len(pos), (2, 512))
            loss = (
                nn.functional.softplus(-net(encode(pos[a]))).mean()
                + nn.functional.softplus(net(encode(neg[b]))).mean()
            )
            idx = torch.randint(len(hist), (256,))
            if regularize and i >= 100:
                weight = net(encode(palette)).sigmoid()
                mass = hist[idx] @ weight
                loss = (
                    loss
                    + 10 * (mass / mass.mean().clamp_min(0.01) - 1).square().mean()
                    + 0.5 * (weight * (1 - weight)).mean()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
        levels = torch.arange(4, 256, 8, dtype=torch.float32)
        colors = torch.cartesian_prod(levels, levels, levels)
        return net(encode(colors / 127.5 - 1)).detach().sigmoid().numpy().ravel()


def learn(images, centers, seed, regularize, chroma=False):
    labels, outside = partition(images.shape[1:3], centers)
    table = fit_table(images, labels, seed, regularize, chroma)
    mass = np.stack([measure(labels, field(table, x) > 0.5) for x in images])
    typical = np.median(mass, axis=0).clip(1)
    print(seed, regularize, typical, np.percentile(mass / typical, [1, 99]), flush=True)
    return Occupancy(table, labels, outside, typical, fit_counts(mass / typical, seed))
