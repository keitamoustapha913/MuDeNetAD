"""Estimate visible part boundaries from the appearance of normal peaks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def learn(images, points, radius, seed):
    rng = np.random.default_rng(seed)
    h, w = images.shape[1:3]
    samples = []
    for im, row in zip(images, points, strict=True):
        p = row[rng.integers(len(row), size=256)]
        angle = rng.random((256, 1)) * 2 * np.pi
        axis = np.concatenate([np.cos(angle), np.sin(angle)], 1)
        distances = np.stack(
            [rng.random((256, 1)) * 0.35, 1 + rng.random((256, 1)) * 0.5]
        )
        x, y = np.rint(p + distances * radius * axis).astype(int).transpose(2, 0, 1)
        samples.append(im[y.clip(0, h - 1), x.clip(0, w - 1)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = (
            torch.tensor(np.concatenate(samples, axis=1), dtype=torch.float32) / 127.5
            - 1
        )
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(300):
            a, b = net(data[:, torch.randint(data.size(1), (512,))])
            loss = F.softplus(-a).mean() + F.softplus(b).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def foreground(im):
        return (
            net(torch.tensor(im, dtype=torch.float32) / 127.5 - 1).squeeze(-1).numpy()
            > 0
        )

    return foreground


def trace(image, points, radius, foreground):
    masks = [np.zeros(image.shape[:2], np.uint8) for _ in range(2)]
    r = round(radius)
    for x, y in np.rint(points).astype(int):
        left, top = max(0, x - r), max(0, y - r)
        region = np.s_[top : y + r + 1, left : x + r + 1]
        colors = foreground(image[region])
        yy, xx = np.indices(colors.shape)
        dist = (xx + left - x) ** 2 + (yy + top - y) ** 2
        support = colors & (dist <= r * r)
        if support.any() and dist[support].min() <= (radius / 2) ** 2:
            _, ids = cv.connectedComponents(np.uint8(support))
            pick = np.where(support, dist, np.inf).argmin()
            obj = ids == ids.flat[pick]
        else:
            obj = dist <= r * r
        masks[0][region] |= np.uint8(obj)
        masks[1][region] |= np.uint8(
            dist <= np.partition(dist.ravel(), obj.sum() - 1)[obj.sum() - 1]
        )
    return tuple(m.astype(bool) for m in masks)
