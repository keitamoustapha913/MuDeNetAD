"""Learn local corruption masks separately for each context-predictive landmark."""

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from .paired_novelty import PairedNovelty


def coordinates(size):
    axis = torch.linspace(-1, 1, size)
    return torch.stack(torch.meshgrid(axis, axis, indexing="ij"))


def corrupt(x, grid):
    """Apply local cut-paste, erasure and color changes, leaving some inputs clean."""
    n = len(x)
    center = torch.rand(n, 2, 1, 1) * 2 - 1
    radius = torch.rand(n, 2, 1, 1) * 0.38 + 0.10
    distance = ((grid - center) / radius).square().sum(1, keepdim=True)
    mask = (distance < 1) & (torch.rand(n, 1, 1, 1) > 0.2)
    sample = F.grid_sample(x, center.transpose(1, 3), align_corners=True)
    offset = torch.rand(n, 3, 1, 1) - 0.5
    mode = torch.randint(3, (n, 1, 1, 1))
    other = torch.where(
        mode == 0,
        x.roll(1, 0).flip(3),
        torch.where(mode == 1, sample, (x + offset).clamp(0, 1)),
    )
    edited = torch.where(mask, other, x)
    target = mask & ((edited - x).abs().mean(1, keepdim=True) > 0.035)
    return edited, target.float()


def fit(examples, seed, steps=500):
    x = torch.from_numpy(examples).permute(0, 3, 1, 2).float() / 255
    grid = coordinates(x.shape[-1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        channels = 5
        for dilation in (1, 1, 2, 3, 1):
            layers.extend(
                [
                    nn.Conv2d(channels, 20, 3, padding=dilation, dilation=dilation),
                    nn.SiLU(),
                ]
            )
            channels = 20
        net = nn.Sequential(*layers, nn.Conv2d(channels, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(steps):
            if i == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0008
            batch = x[torch.randint(len(x), (24,))]
            noisy, target = corrupt(batch, grid)
            pred = net(torch.cat([noisy, grid.expand(len(batch), -1, -1, -1)], 1))
            loss = F.binary_cross_entropy_with_logits(
                pred, target, pos_weight=torch.tensor(10.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class LandmarkDenoise(PairedNovelty):
    @staticmethod
    def prepare(examples, seed):
        return fit(examples, seed)

    @staticmethod
    @torch.no_grad()
    def difference(net, query):
        x = torch.from_numpy(query).permute(2, 0, 1).float() / 255
        data = torch.cat([x, coordinates(x.shape[-1])])[None]
        return cv.blur(net(data)[0, 0].sigmoid().numpy(), (3, 3))
