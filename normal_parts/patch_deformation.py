"""Segment smooth deformations of components discovered in normal images."""

import torch
from torch import nn
from torch.nn import functional as F


def deform(images, prior, centers, sx, sy):
    """Move a region of the normal template in a random direction."""
    n = len(images)

    def rand(a, b):
        return torch.rand(n, 1, 1) * (b - a) + a

    coords = centers[torch.randint(len(centers), (n,))]
    distance = (sx - coords[:, 0, None, None]) ** 2 + (
        sy - coords[:, 1, None, None]
    ) ** 2
    shift = rand(5, 14) * torch.exp(-0.5 * distance / rand(5, 12) ** 2)
    shift[::3] = 0
    angle = rand(0, 6.283)
    grid = torch.stack([sx + angle.cos() * shift, sy + angle.sin() * shift], -1) / 23.5
    damaged = F.grid_sample(
        images[:, None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[:, 0]
    target = (shift > 3) & ((prior > 0.25) | (damaged > 100))
    return damaged, target


def learn(tiles, seed, steps=600):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, dilation=4, padding=4),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    data = torch.tensor(tiles).float()
    sy, sx = torch.meshgrid(
        torch.arange(48) - 23.5, torch.arange(48) - 23.5, indexing="ij"
    )
    prior = data.median(0).values
    ref = (prior - prior.min()) / (prior.max() - prior.min()).clamp(min=1)
    centers = torch.stack([sx, sy], -1)[ref > 0.5]
    if not len(centers):
        return None

    def prepare(images):
        smooth = F.avg_pool2d(images, 7, 1, 3, count_include_pad=False)
        return torch.stack(
            [images / 128 - 1, ref.expand_as(images), (images - smooth) / 20], 1
        ).contiguous(memory_format=torch.channels_last)

    for _ in range(steps):
        batch = data[torch.randint(len(data), (24,))]
        corrupted, labels = deform(batch, ref, centers, sx, sy)
        pred = net(prepare(corrupted))[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            pred, labels.float(), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    @torch.no_grad()
    def evaluate(images):
        return torch.cat(
            [
                net(prepare(x))[:, 0].sigmoid()
                for x in torch.tensor(images).float().split(64)
            ]
        ).numpy()

    return evaluate
