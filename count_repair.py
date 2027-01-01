"""Learn which appearance counts are excessive from synthetic region exchanges."""

import torch
from torch import nn
from torch.nn import functional as F

from masked_inventory import BLOCKS, SIDE, TYPES, inventory, unpack


def exchange(bank, batch):
    n = len(bank)
    row = torch.randint(n, (batch,))
    donor = (row + torch.randint(1, n, (batch,))) % n
    original = bank[row]
    # Half of donors supply another location and half preserve the location.
    other = bank[donor].clone()
    shifted = torch.rand(batch) < 0.5
    order = torch.rand(batch, BLOCKS).argsort(1)
    other[shifted] = other[shifted].gather(
        1, order[shifted, :, None].expand(-1, -1, TYPES)
    )
    strength = torch.rand(batch, 1, 1) * 0.5
    selection = (torch.rand(batch, BLOCKS, 1) < strength).float()
    mix = selection * torch.rand(batch, 1, 1).sqrt()
    observed = original + mix * (other - original)
    return observed, (observed - original).relu()


class Repair(nn.Module):
    def __init__(self, bank, context):
        super().__init__()
        self.register_buffer("mean", bank.mean(0))
        self.register_buffer(
            "spread", bank.std(0, unbiased=False).clamp_min(1 / SIDE**2)
        )
        self.context = context
        self.global_net = nn.Sequential(
            nn.Linear(BLOCKS * TYPES, 96), nn.SiLU(), nn.Linear(96, 32)
        )
        self.site = nn.Parameter(torch.randn(BLOCKS, 16) * 0.1)
        self.decoder = nn.Sequential(
            nn.Linear(2 * TYPES + 16 + 32, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, TYPES),
        )

    def forward(self, counts):
        residual = (counts - self.mean) / self.spread
        z = (
            self.global_net(residual.flatten(1))
            if self.context
            else counts.new_zeros(len(counts), 32)
        )
        x = torch.cat(
            [
                residual,
                counts.sqrt(),
                self.site.expand(len(counts), -1, -1),
                z[:, None].expand(-1, BLOCKS, -1),
            ],
            2,
        )
        return self.decoder(x)


@torch.random.fork_rng(devices=[])
def train(labels, seed, context, steps=700):
    bank = inventory(labels)
    torch.manual_seed(seed)
    net = Repair(bank, context)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        observed, extra = exchange(bank, 64)
        logits = net(observed)
        loss = (observed * F.softplus(logits) - extra * logits).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Fields:
    def __init__(self, labels, seed, steps=700):
        self.models = [train(labels, seed, c, steps) for c in (False, True)]

    @torch.no_grad()
    def __call__(self, model, labels, *, inverse=None):
        counts = inventory(labels)
        scores = []
        for net in self.models:
            logits = net(counts)
            scores.append(logits.gather(2, labels))
        values = torch.stack(scores, 1)
        if inverse is not None:
            values = values.flatten(2)[:, :, inverse].reshape_as(values)
        grid = unpack(values).reshape(len(labels), 2, 32, 32)
        smooth = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False)
        return smooth[:, [0, 0, 1, 1]].numpy()
