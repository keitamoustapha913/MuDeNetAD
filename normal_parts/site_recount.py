"""Learn evidence of missing and surplus peaks before pooling healthy photos."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import site_spacing


def rank_gaps(x):
    return nn.functional.normalize(-x.diff(dim=1), dim=1)


def examples(t, k):
    """Balance intact rankings with one peak dropped or borrowed from another view."""
    n, w = t.shape
    idx = torch.arange(w - 1)[None, :]
    drop = torch.randint(k, (n, 1))
    minus = t.gather(1, idx + (idx >= drop))
    extra = t[torch.randint(n, (n,)), torch.randint(k, (n,))]
    plus = torch.cat([t, extra[:, None]], 1).sort(descending=True).values[:, : w - 1]
    return torch.cat([t[:, :-1], minus, plus])


def _fit(v, k, seed):
    torch.manual_seed(seed)
    x = torch.tensor(v, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1] - 2, 32), nn.SiLU(), nn.Linear(32, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(120):
        xx = examples(x[torch.randint(len(x), (64,))], k)
        pred = net(rank_gaps(xx))
        loss = nn.functional.cross_entropy(pred, torch.arange(3).repeat_interleave(64))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def probabilities(net, v):
    x = torch.tensor(v, dtype=torch.float32)
    return net(rank_gaps(x[:, :-1])).softmax(1).numpy()


@dataclass
class Recount:
    spacing: nn.Module
    k: int
    model: nn.Module | None

    @classmethod
    def learn(cls, train, seed=42):
        # Keep two spare ranks for edits at the largest supported count.
        spacing = site_spacing.fit(train[::12, :21, 0], seed)
        other = train[np.arange(len(train)) % 12 != 0]
        k = site_spacing.count(spacing, other[:, :21])[0] if len(other) else 0
        with torch.random.fork_rng(devices=[]):
            model = _fit(other[:, :, 0], k, seed) if k else None
        return cls(spacing, k, model)

    def supports(self, held):
        if self.model is None:
            return False
        votes = probabilities(self.model, held[:, :, 0])[:, 0]
        votes[held[:, 0, 0] == held[:, -2, 0]] = 0
        return bool(votes.mean() > 0.5)

    def resolve(self, pop, train, held):
        if not self.supports(held):
            return "spatial", pop, None
        return site_spacing.layout(self.spacing, pop, train, held, self.k)
