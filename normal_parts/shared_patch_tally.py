"""Learn a patch vocabulary whose totals are stable under healthy variation."""

import copy

import torch
from torch import nn


def pairs(n, width, generator, side=24):
    # Exchange disjoint blocks so a swap preserves every descriptor exactly.
    blocks = (
        torch.arange(side**2)
        .reshape(side // width, width, side // width, width)
        .transpose(1, 2)
        .reshape(-1, width**2)
    )
    a = torch.randint(len(blocks), (n,), generator=generator)
    b = (a + torch.randint(1, len(blocks), (n,), generator=generator)) % len(blocks)
    return blocks[a], blocks[b]


def edits(x, source, destination):
    row = torch.arange(len(x))[:, None]
    duplicate = x.clone()
    duplicate[row, destination] = x[row, source]
    moved = duplicate.clone()
    moved[row, source] = x[row, destination]
    return moved, duplicate


def learn(x, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 16), nn.Softmax(-1)
        )
        initial = copy.deepcopy(net)
        opt = torch.optim.Adam(net.parameters(), lr=0.005)
        rng = torch.Generator().manual_seed(seed)
        for i in range(240):
            batch = 24
            p = net(x[torch.randint(len(x), (batch,))])
            row = torch.arange(batch)[:, None]
            a, b = pairs(batch, (2, 4, 6)[i % 3], rng)
            change = (p[row, a] - p[row, b]).sum(1)
            variation = p.sum(1).var(0)
            gain = (change.square().mean(0) / (variation + 0.01)).log1p().mean()
            freq = p.mean((0, 1))
            entropy = -(freq * freq.clamp_min(1e-8).log()).sum()
            loss = -gain - 0.1 * entropy
            opt.zero_grad()
            loss.backward()
            opt.step()
    return initial, net


class Tally:
    def __init__(self, profiles):
        self.center = profiles.double().mean(0)
        self.scale = profiles.double().sum(1).std(0).clamp_min(0.1)

    def scores(self, p):
        residual = p.double() - self.center
        delta = residual.sum(1) / self.scale
        # Contributions sum to the squared standardized deviation before clipping.
        contribution = (residual * (delta / self.scale)[:, None]).sum(2)
        return delta.square().sum(1), contribution.relu().float()
