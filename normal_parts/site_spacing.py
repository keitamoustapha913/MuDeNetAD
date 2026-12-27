"""Learn to distinguish overlapping ranks from consistently separated populations."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .peak_set import Population
from .site_set import site_centers


def encode(x):
    ordered = x.sort(dim=1).values
    mu = ordered.mean((1, 2), keepdim=True)
    return (
        (ordered - mu)
        / (ordered - mu).square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    ).flatten(1)


def _fit(scores, seed, margin):
    torch.manual_seed(seed)
    x = torch.tensor(scores, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    choices = torch.arange(1, x.shape[-1])
    for _ in range(100):
        rank = choices[torch.randint(len(choices), (64, 1, 1))]
        ids = torch.randint(x.shape[-2], (64, 16, 1))
        cols = rank - torch.arange(2)
        if x.ndim == 3:
            raw = x[torch.randint(len(x), (64, 1, 1)), ids, cols]
        else:
            raw = x[ids, cols]
        lo, hi = raw.flatten(1).sort(1).values.chunk(2, dim=1)
        if margin:
            hi = hi + raw.std(dim=(1, 2), unbiased=False)[:, None]
        samples = torch.cat([raw, torch.stack([lo, hi], 2)])
        labels = torch.arange(len(samples)) >= 64
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(encode(samples))[:, 0], labels.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, x):
    if np.array_equal(x[:, 0], x[:, 1]):
        return 0.0
    a = torch.as_tensor(x, dtype=torch.float32)
    b = torch.quantile(a, (torch.arange(16) + 0.5) / 16, dim=0)
    return float(net(encode(b[None])).sigmoid().item())


def fit(scores, seed=42, *, margin=False):
    """Use real neighboring ranks as noisy negatives and sorted splits as positives."""
    with torch.random.fork_rng(devices=[]):
        return _fit(scores, seed, margin)


def count(net, rows):
    """Compare every possible boundary against the no-population alternative."""
    best, k = max(
        (score(net, rows[:, [j, j - 1], 0]), j) for j in range(2, rows.shape[1])
    )
    return (k if best > 0.5 else 0), best


def distances(centers, points):
    """Compare each site's nearest observation to its closest alternative."""
    return np.stack(
        [np.sort(cdist(centers, x), axis=1)[:, :2] for x in points]
    ).reshape(-1, 2)


def corroborate(net, train, k):
    """Keep the peak search and neural fitting photos out of the second vote."""
    other = train[np.arange(len(train)) % 12 != 0]
    return k if k and len(other) and count(net, other)[0] == k else 0


def resolve(net, pop, train, held):
    k, _ = count(net, held)
    if not corroborate(net, train, k):
        return "spatial", pop, None
    return layout(net, pop, train, held, k)


def layout(net, pop, train, held, k):
    """Route a confirmed count using the learned site separation score."""
    if k != pop.count:
        low, high = np.quantile(train[::12, :, 0], [0.05, 0.95], axis=0)
        a, b = low[k - 1], high[k]
        if b <= 0:
            return "spatial", pop, None
        pop = Population(pop.radius, k, float((a + b) / 2), float(a / b))
    points = held[:, :k, 1:]
    centers = site_centers(train[:, :k, 1:])
    stationary = score(net, distances(centers, points)) > 0.5
    return ("stationary" if stationary else "mobile"), pop, centers
