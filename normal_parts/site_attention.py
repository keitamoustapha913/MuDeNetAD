"""Infer a context for each cell from healthy image comparisons."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .site_rerank import conditional


def differences(a, b, seed, draws=8192):
    """Compare two candidate photos with a third. Never compare a photo to itself."""
    rng = np.random.default_rng(seed)
    same = a is b
    if len(b) < 3:
        raise ValueError("Need three references")
    q = rng.integers(len(a), size=draws)
    i = rng.integers(len(b) - same, size=draws)
    if same:
        i += i >= q
    j = rng.integers(len(b) - 1 - same, size=draws)
    if same:
        j += j >= np.minimum(q, i)
        j += j >= np.maximum(q, i)
    else:
        j += j >= i

    def dist(idx):
        return np.sqrt(np.mean((a[q] - b[idx]) ** 2, axis=-1)).reshape(draws, -1)

    return dist(i) - dist(j)


def relations(bank, seed=109):
    z = differences(bank, bank, seed)
    scale = np.sqrt(np.mean(z**2, 0)).clip(0.001)
    z = z / scale
    c = z.T @ z / len(z)
    # Summarize the reliability and specificity of both ends of each edge.
    np.fill_diagonal(c, 0)
    cols = [c]
    for v in [scale, c.mean(1), c.max(1), c.std(1)]:
        cols.extend([np.broadcast_to(v[:, None], c.shape), np.broadcast_to(v, c.shape)])
    return np.stack(cols, -1), scale


@dataclass
class Profile:
    features: torch.Tensor
    scale: np.ndarray
    shape: tuple

    @classmethod
    def learn(cls, model):
        x, scale = relations(model.bank)
        return cls(torch.from_numpy(x), scale, model.bank.shape[1:3])

    def gram(self, model, validation):
        a = (validation - model.center) / model.scale
        z = differences(a, model.bank, 151) / self.scale
        return torch.from_numpy(z.T @ z / len(z))

    def mask(self, radius=0):
        points = np.indices(self.shape).reshape(2, -1).T
        return torch.from_numpy(abs(points[:, None] - points).max(-1) <= radius)

    def weights(self, net=None, radius=0, shuffle=False):
        with torch.no_grad():
            logits = (
                self.features[:, :, 0] * 10
                if net is None
                else net(self.features).squeeze(-1)
            )
            if shuffle:
                logits = logits.roll(len(logits) // 2, 0)
            w = logits.masked_fill(self.mask(radius), -torch.inf).softmax(1)
            return w.numpy() / self.scale[None, :]


def fit(groups, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(9, 12), nn.SiLU(), nn.Linear(12, 1))
        data = [(p.features, p.mask(), gram) for p, gram in groups]
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for i in range(steps):
            x, mask, gram = data[i % len(data)]
            logits = net(x).squeeze(-1)
            w = logits.masked_fill(mask, -torch.inf).softmax(1)
            # MSE of predicted relative distance up to the constant target energy.
            loss = ((w @ gram - 2 * gram) * w).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def select(d, w):
    costs = w @ d.reshape(-1, d.shape[-1])
    ids = np.argpartition(costs, 15, axis=-1)[:, :16]
    return ids.reshape(*d.shape[:2], 16)


def maps(model, grid, weights):
    d = model.distances(grid)
    near, far = model.context(d)
    raw = np.partition(d, 3, axis=-1)[..., :4].mean(-1)
    return np.stack(
        [raw, conditional(d, near), conditional(d, far)]
        + [conditional(d, select(d, w)) for w in weights]
    )
