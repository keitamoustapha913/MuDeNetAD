"""Learn whether a landmark view belongs with the rest of the photograph."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Pairing(nn.Module):
    def __init__(self, width, context):
        super().__init__()

        def head(n):
            return nn.Sequential(nn.Linear(n, 32), nn.SiLU(), nn.Linear(32, 8))

        self.local = head(width)
        self.global_view = head(context)

    def forward(self, x, y):
        a = F.normalize(self.local(x), dim=-1)
        b = F.normalize(self.global_view(y), dim=-1)
        return torch.einsum("ikd,jd->kij", a, b)

    @classmethod
    def fit(cls, x, y, seed, shuffled=False, steps=250, *, coupled=False):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(x.size(-1), y.size(-1))
            order = torch.randperm(len(x))
            if shuffled:
                y = y[order]
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            # For multi-exposure data draw each view independently, keeping
            # batch order and initial parameters matched to the single view.
            generator = torch.Generator().manual_seed(seed + 1)
            for _ in range(steps):
                ids = torch.randperm(len(x))[:32]
                if x.ndim == 4:
                    a, b = torch.randint(x.size(1), (2, len(ids)), generator=generator)
                    scores = net(x[ids, a], y[ids, a if coupled else b]) * 5
                else:
                    scores = net(x[ids], y[ids]) * 5
                loss = -F.log_softmax(scores, -1).diagonal(dim1=1, dim2=2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            return net.eval()


def normalize(train, other, floor):
    mean = train.mean(0)
    scale = train.std(0).clamp_min(floor)
    return [(v - mean) / scale for v in (train, other)]


def evidence(sim):
    # Compare each true partner with all other photos at the same slot.
    n = sim.size(1)
    actual = sim.diagonal(dim1=1, dim2=2)
    gain = actual - (sim.sum(2) - actual) / (n - 1)
    return gain.mean(1) > 2 * gain.std(1) / np.sqrt(n), gain


@torch.no_grad()
def score(net, val, test):
    paired = net(*val)
    active, gain = evidence(paired)
    cutoff = paired.diagonal(dim1=1, dim2=2).amin(1)
    observed = net(*test).diagonal(dim1=1, dim2=2)
    return gain.tolist(), ((observed < cutoff[:, None]) & active[:, None]).T.numpy()


DRAWS = 999


def permutation_counts(sim):
    """How often is the worst reassigned match at least as good as the true worst?"""
    n = sim.size(1)
    rng = np.random.default_rng(42)
    assignments = torch.tensor(np.stack([rng.permutation(n) for _ in range(DRAWS)]))
    cutoff = sim.diagonal(dim1=1, dim2=2).amin(1)
    minima = sim[:, torch.arange(n), assignments].amin(-1)
    return (minima >= cutoff[:, None]).sum(1)


def passes(counts):
    # Include the observed arrangement and correct for testing multiple slots.
    return (counts + 1) * len(counts) <= 0.05 * (DRAWS + 1)
