"""Learn a stable inventory by comparing objects within and across photographs."""

import torch
from torch import nn

from moving_exchange import Inventory, regroup


class Balance(nn.Module):
    def __init__(self, bank):
        super().__init__()
        base = Inventory(bank)
        self.register_buffer("center", base.center)
        self.register_buffer("spread", base.spread)
        self.encoder = base.encoder
        self.register_buffer("expected", torch.zeros(8))

    def assignments(self, bank):
        return self.encoder((bank - self.center) / self.spread)

    def forward(self, bank):
        return (self.assignments(bank).sum(1) - self.expected).abs().sum(1) / 2


def loss(weights):
    """Reward confident distinctions that recur within each photograph."""
    counts = weights.sum(1)
    scatter = counts.var(0, unbiased=False).sum()
    contrast = weights.var(1, unbiased=False).sum(-1).mean()
    return scatter - contrast


@torch.random.fork_rng(devices=[])
def fit(bank, seed, *, control=False, steps=800):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    intact = regroup(bank, torch.Generator().manual_seed(seed + 2)) if control else bank
    model = Balance(bank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        batch = intact[torch.randperm(len(intact), generator=gen)[:96]]
        objective = loss(model.assignments(batch))
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    with torch.no_grad():
        model.expected.copy_(model.assignments(intact).sum(1).mean(0))
    return model.eval()


def confidence(model, bank):
    top = model.assignments(bank).topk(2).values
    return (top[..., 0] - top[..., 1]).amin(1)


@torch.no_grad()
def decisions(model, bank, valid, observed):
    threshold = model(valid).max()
    floor = confidence(model, bank).quantile(0.1)
    alerts = model(observed) > threshold
    return (
        float(threshold),
        float(floor),
        alerts,
        alerts & (confidence(model, observed) >= floor),
    )
