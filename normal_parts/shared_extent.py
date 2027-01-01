"""Learn the extent of simulated displacements using only healthy feature maps."""

import torch
from torch import nn
from torch.nn import functional as F


def simulate(bank, gen):
    n = len(bank)
    hw = torch.randint(3, 33, (n, 2, 1), generator=gen)
    hw[::5] = 32
    start = (torch.rand(n, 2, 1, generator=gen) * (33 - hw)).long()
    inside = torch.arange(32) - start
    y, x = ((inside >= 0) & (inside < hw)).unbind(1)
    mask = y[:, :, None] & x[:, None, :]
    donor = bank.roll(1, 0).view(n, 32, 32, -1)
    offsets = torch.randint(1, 32, (n, 2, 1), generator=gen)
    pos = (offsets + torch.arange(32)) % 32
    shifted = donor[
        torch.arange(n)[:, None, None], pos[:, 0, :, None], pos[:, 1, None, :]
    ]
    shifted[1::3] = shifted[1::3, :1, :1].clone()
    alpha = torch.rand(n, 1, 1, generator=gen) * 0.9 + 0.1
    changed = torch.lerp(bank, shifted.reshape_as(bank), alpha)
    return torch.where(mask.flatten(1)[..., None], changed, bank), mask.float()


def features(fields):
    return torch.asinh(fields[:, :3])


@torch.random.fork_rng(devices=[])
def fit(groups, seed, shuffle=False):
    torch.manual_seed(seed)
    x, y = map(torch.cat, zip(*groups, strict=True))
    if shuffle:
        y = y.roll(1, 0)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(360):
        i = torch.randint(len(x), (16,))
        logits = net(x[i])[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, y[i])
        optim.zero_grad()
        loss.backward()
        optim.step()
    return net.eval()


@torch.no_grad()
def predict(net, fields):
    return torch.cat([net(x)[:, 0].sigmoid() for x in features(fields).split(24)])


def choose(old, medium, learned, mode, size=None):
    """Select a complete outline from predicted areas alone."""
    if mode == "raw":
        return "learned"
    if not medium:
        return "old"
    if mode in ("direction", "contract"):
        if learned > medium and old > medium:
            return "old"
        return "learned" if mode == "contract" and 0 < learned < medium else "medium"
    if mode in ("broad", "single", "trim"):
        if size is None or size <= 0:
            raise ValueError("Missing image area")
        if medium >= size / 4 and (mode == "single" or learned >= size / 4):
            return "old" if old > medium else "medium"
        return "learned" if mode == "trim" and 0 < learned < medium else "medium"
    if mode == "replace":
        return "learned" if learned else "medium"
    if mode == "nearest":
        if old and learned and abs(old - learned) < abs(medium - learned):
            return "old"
        return "medium"
    if mode == "expand":
        return "learned" if learned > medium else "medium"
    raise ValueError(mode)


def review(prior, medium, learned, mode="contract"):
    masks = {"old": prior, "medium": medium, "learned": learned}
    return masks[
        choose(*(int(mask.sum()) for mask in masks.values()), mode, prior.size)
    ]
