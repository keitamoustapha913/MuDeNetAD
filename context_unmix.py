"""Segment distorted copies in mixtures of normal components."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def crops(images, sites):
    tiles = []
    for i, (l, t, r, b) in sites:
        tile = images[i, t:b, l:r]
        planes = np.stack([np.ptp(tile, axis=2), tile.mean(2)], -1).astype("f")
        tiles.append(cv.resize(planes, (32, 32), interpolation=cv.INTER_AREA))
    return torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2) / 255


def mix(x, y, cutoff, stretch=True):
    n = len(x)
    mask = y[:, :1] > cutoff
    src = y * mask
    if stretch == "oval":
        axis = torch.rand(n, 1, 1) * torch.pi
        yy, xx = torch.meshgrid(
            torch.arange(y.size(2)), torch.arange(y.size(3)), indexing="ij"
        )
        cx, cy = torch.rand(2, n, 1, 1) * 0.6 + 0.2
        dx, dy = xx - cx * y.size(3), yy - cy * y.size(2)
        u = dx * axis.cos() + dy * axis.sin()
        v = dy * axis.cos() - dx * axis.sin()
        ratio = 1 + torch.rand(n, 1, 1) * 3
        area = mask.float().sum((2, 3), keepdim=True)[:, 0]
        dest = (u.square() / ratio + v.square() * ratio < area / torch.pi)[:, None]
        src = dest.float()
    elif stretch:
        scale = torch.rand(n, 2) * 0.85 + 0.65
        angle = torch.rand(n) * 6.28
        a, b = angle.cos(), angle.sin()
        matrix = torch.stack([a, -b, b, a], 1).view(n, 2, 2) * scale[:, None, :]
        center = F.affine_grid(
            torch.eye(2, 3)[None].expand(n, -1, -1), y.shape, align_corners=False
        )
        weight = mask.permute(0, 2, 3, 1)
        origin = (center * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)
        dest = torch.rand(n, 2) * 1.1 - 0.55
        delta = origin - torch.bmm(matrix, dest[:, :, None]).squeeze(2)
        theta = torch.cat([matrix, delta[:, :, None]], 2)
        grid = F.affine_grid(theta, y.shape, align_corners=False)
        src = F.grid_sample(src, grid, align_corners=False)
    return torch.maximum(x, src), (src[:, :1] > cutoff).float()


@torch.random.fork_rng(devices=[])
def learn(bank, cutoff, seed, steps=550, stretch=True):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x, y = bank[torch.randint(len(bank), (2, 24))]
        z, target = mix(x, y, cutoff, stretch)
        real = torch.maximum(x[:8], y[:8])
        inputs = torch.cat([z, real])
        labels = torch.cat([target, torch.zeros_like(target[:8])])
        if stretch in ("oval", "binary"):
            inputs = (inputs[:, :1] > cutoff).float().repeat(1, 2, 1, 1)
        logits = net(inputs)
        loss = F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.binary = stretch in ("oval", "binary")
    return net.eval()


@torch.no_grad()
def proposals(model, images, sites, threshold):
    if not sites:
        return [{}, {}, {}]
    inputs = crops(images, sites)
    if getattr(model, "binary", False):
        inputs = (inputs[:, :1] > threshold / 255).float().repeat(1, 2, 1, 1)
    maps = model(inputs).sigmoid().numpy()[:, 0]
    results = [{}, {}, {}]
    for (i, (l, t, r, b)), field in zip(sites, maps, strict=True):
        foreground = np.ptp(images[i, t:b, l:r], axis=2) > threshold
        prob = cv.resize(field, (r - l, b - t))
        for out, level in zip(results, (0.5, 0.75, 0.9), strict=True):
            chosen = foreground & (prob > 0.5)
            if prob[foreground].max(initial=0) < level or not chosen.any():
                chosen = foreground
            mask = cv.dilate(
                chosen.astype("uint8"),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)),
            )
            out.setdefault(i, np.zeros(images.shape[1:3], bool))
            out[i][t:b, l:r] = mask
    return results


def balanced(original, candidate, count):
    """Only split a single excess warning into two comparably sized regions."""
    return count == 1 and original > 0 and original <= 3 * candidate <= 2 * original
