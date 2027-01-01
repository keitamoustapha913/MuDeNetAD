"""Learn an unordered inventory by distinguishing intact sets from recombinations."""

import torch
from torch import nn
from torch.nn import functional as F


def describe(tiles):
    """Remove candidate order within the crop's symmetry group, retaining spatial detail."""
    n, k = tiles.shape[:2]
    x = F.avg_pool2d(tiles.flatten(0, 1), 2)
    x = (x + x.flip(-1) + x.flip(-2) + x.flip((-1, -2))) / 4
    x = (x + x.transpose(-1, -2)) / 2
    return x.reshape(n, k, -1)


def regroup(bank, gen):
    n, k, d = bank.shape
    return bank.flatten(0, 1)[torch.randperm(n * k, generator=gen)].view(n, k, d)


def replace_one(bank, gen):
    n, k, _ = bank.shape
    if n < 2:
        raise ValueError("Need distinct source images")
    row = torch.arange(n)
    donor = (row + torch.randint(1, n, (n,), generator=gen)) % n
    target = torch.randint(k, (n,), generator=gen)
    source = torch.randint(k, (n,), generator=gen)
    result = bank.clone()
    result[row, target] = bank[donor, source]
    return result


class Inventory(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.register_buffer("center", bank.mean((0, 1)))
        self.register_buffer("spread", bank.std((0, 1), unbiased=False).clamp_min(0.05))
        self.encoder = nn.Sequential(
            nn.Linear(bank.shape[-1], 48), nn.SiLU(), nn.Linear(48, 8), nn.Softmax(-1)
        )
        self.head = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, bank):
        weights = self.encoder((bank - self.center) / self.spread)
        return self.head(weights.sum(1)).flatten()


@torch.random.fork_rng(devices=[])
def learn(bank, seed, *, control=False, steps=800):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    intact = regroup(bank, torch.Generator().manual_seed(seed + 2)) if control else bank
    model = Inventory(bank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        batch = intact[torch.randperm(len(intact), generator=gen)[:96]]
        altered = replace_one(batch, gen)
        scores = model(torch.cat([batch, altered]))
        real, fake = scores.chunk(2)
        loss = F.softplus(real).mean() + F.softplus(-fake).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def probe(model, valid):
    original = model(valid)
    gen = torch.Generator().manual_seed(410)
    altered = torch.stack([model(replace_one(valid, gen)) for _ in range(32)])
    return float(((altered > original).float() + 0.5 * (altered == original)).mean())
