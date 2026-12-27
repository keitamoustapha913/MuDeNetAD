"""Recognize recurring components when part of their appearance disappears."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def resize(image, radius):
    factor = 4 / radius
    return (
        cv.resize(
            image, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA
        ).astype("f")
        / 255
    )


def targets(shape, centers, types):
    y, x = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    coords = torch.stack([x, y], -1)
    distance = (centers[:, :, None, None] - coords).square().sum(-1)
    field = torch.exp(-distance / (2 * 1.1**2))
    return coords, torch.stack(
        [(field * (types == i)[:, :, None, None]).amax(1) for i in range(2)], 1
    )


def fit(images, centers, types, seed, hide, steps=400):
    data = torch.from_numpy(np.stack(images))
    points = torch.from_numpy(centers.astype("f"))
    coords, target = targets(data.shape[1:3], points, torch.from_numpy(types))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        layers = []
        channels = 3
        for dilation in (1, 1, 2, 2, 1):
            layers.extend(
                [
                    nn.Conv2d(
                        channels, 12, 3, padding=dilation, dilation=dilation, bias=False
                    ),
                    nn.BatchNorm2d(12),
                    nn.SiLU(),
                ]
            )
            channels = 12
        model = nn.Sequential(*layers, nn.Conv2d(channels, 2, 1)).to(
            memory_format=torch.channels_last
        )
        optim = torch.optim.AdamW(model.parameters(), lr=0.005)
        for step in range(steps):
            if step == steps * 4 // 5:
                optim.param_groups[0]["lr"] = 0.001
            ids = torch.randint(len(data), (6,))
            x = data[ids]
            t = target[ids]
            index = torch.randint(points.shape[1], (len(ids),))
            angle = torch.rand(len(ids)) * 2 * np.pi
            offset = torch.stack([angle.cos(), angle.sin()], 1)
            center = points[ids, index] + offset * (torch.rand(len(ids), 1) * 2 + 3)
            cut = (coords - center[:, None, None]).square().sum(-1) < (
                torch.rand(len(ids), 1, 1) * 2 + 2
            ) ** 2
            color = x.mean((1, 2), keepdim=True) * (0.4 + torch.rand(len(ids), 1, 1, 1))
            if hide:
                x = torch.where(cut[..., None], color, x)
            if step % 2:
                x, t = x.flip(1), t.flip(2)
            if step % 4 < 2:
                x, t = x.flip(2), t.flip(3)
            logits = model((x * 2 - 1).permute(0, 3, 1, 2))
            loss = F.binary_cross_entropy_with_logits(
                logits, t, pos_weight=torch.tensor(6.0)
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    return model.eval()


@torch.no_grad()
def locate(model, image, count):
    heat = model((torch.from_numpy(image[None]) * 2 - 1).permute(0, 3, 1, 2))[0]
    scores, types = heat.max(0)
    pool = F.max_pool2d(scores[None], 9, 1, 4)[0]
    values, ids = (
        scores.masked_fill(scores < pool, -torch.inf).flatten().topk(count + 1)
    )
    y, x = np.unravel_index(ids.numpy(), scores.shape)
    return np.column_stack((values.numpy(), types.flatten()[ids].numpy(), x, y))


def complete(row, expected, limit):
    return bool(
        row[-2, 0] > limit and row[-1, 0] <= limit and row[:-1, 1].sum() == expected
    )
