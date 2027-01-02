"""Find patch measurements whose totals stay stable across healthy photographs."""

from dataclasses import dataclass

import torch
from torch import nn

from .shared_predictive_groups import SIDE


def remix(x, seed, width=1):
    """Permute photos separately per block, retaining every location's distribution."""
    if width < 1 or SIDE % width or x.size(1) != SIDE * SIDE:
        raise ValueError("Block width must tile the patch grid")
    axis = torch.arange(SIDE) // width
    block = (axis[:, None] * (SIDE // width) + axis).flatten()
    rng = torch.Generator().manual_seed(seed)
    perm = torch.rand(len(x), (SIDE // width) ** 2, generator=rng).argsort(0)
    return x[perm[:, block], torch.arange(len(block))]


@torch.random.fork_rng(devices=[])
def learn(x, seed, steps=250):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, 8))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        a = net(x[torch.randperm(len(x))[:24]])
        a = a - a.mean(0)
        totals = a.sum(1)
        z = a.flatten(0, 1)
        cov = z.T @ z / len(z)
        # Keep distinct responses at individual cells while suppressing changes
        # in their sum. The identity target penalizes constant outputs.
        loss = (
            totals.square().mean() / a.shape[1]
            + 0.2 * (cov - torch.eye(8)).square().sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


@dataclass
class Inventory:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor
    expected: torch.Tensor
    precision: torch.Tensor

    @classmethod
    def fit(cls, x, seed, control="trained", steps=250):
        if control not in ("random", "remixed", "trained"):
            raise ValueError(control)
        center = x.mean((0, 1))
        scale = x.flatten(0, 1).std(0).clamp_min(0.03)
        source = (x - center) / scale
        inputs = remix(source, seed) if control == "remixed" else source
        net = learn(inputs, seed, 0 if control == "random" else steps)
        values = net(source)
        expected = values.mean(0)
        cov = torch.cov((values - expected).sum(1).T)
        return cls(
            net,
            center,
            scale,
            expected,
            torch.linalg.inv(cov + 0.1 * torch.eye(len(cov))),
        )

    def explain(self, x, adjust=False):
        delta = self.net((x - self.center) / self.scale) - self.expected
        total = delta.sum(1)
        direction = total @ self.precision if adjust else total
        # Signed contributions add up to the image's squared distance.
        return (total * direction).sum(-1), (delta * direction[:, None]).sum(-1)

    def predict(self, valid, test, adjust=False, quantile=1.0):
        limit = self.explain(valid, adjust)[0].quantile(quantile)
        score, evidence = self.explain(test, adjust)
        warning = evidence > evidence.amax(1, keepdim=True) * 0.1
        return score, warning & (score[:, None] > limit)
