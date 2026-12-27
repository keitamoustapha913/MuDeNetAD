"""Predict absent angular sectors from incomplete normal examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def polar(im, centers, radius):
    angle = np.arange(80) * np.pi / 40
    axes = np.stack([np.cos(angle), np.sin(angle)], 1)
    xy = (
        centers[:, None, None]
        + np.linspace(0.1, 1.35, 24)[None, :, None, None] * radius * axes
    )
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return (
        cv.remap(gray, xy.reshape(-1, 80, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(centers), 24, 80)
        .astype("f")
        / 255
    )


def fit(samples, seed):
    data = torch.from_numpy(samples.reshape(-1, 24, 80))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(24, 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 16, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        optim = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(250):
            x = data[torch.randint(len(data), (64,))]
            delta = (torch.arange(80) - torch.randint(80, (64, 1)) + 40) % 80 - 40
            hidden = delta.abs() < torch.randint(1, 21, (64, 1))
            hidden[::3] = False
            color = x[:, :4].mean((1, 2), keepdim=True)
            modified = torch.where(
                hidden[:, None], color + 0.025 * torch.randn_like(x), x
            )
            logits = net(modified + 0.02 * torch.randn_like(x))[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, hidden.float())
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval()


@torch.no_grad()
def score(net, profiles):
    return net(torch.from_numpy(profiles)).sigmoid()[:, 0].numpy()


def masks(shape, point, radius, signals):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dx = x - point[0]
    dy = y - point[1]
    disk = dx**2 + dy**2 <= (1.15 * radius) ** 2
    angles = np.rint(np.arctan2(dy, dx) * (40 / np.pi)).astype(int) % 80
    return disk, disk & (signals[angles] > 0.5)
