"""Recognize unexpected local colors by contrasting healthy pixels with noisy copies."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def pixels(im):
    return cv.blur(im, (3, 3)).astype(np.int32) // 4


def index(im):
    b, g, r = cv.split(pixels(im))
    return (b * 64 + g) * 64 + r


def colorfit(train, seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.choice(pixels(im).reshape(-1, 3), 1024) for im in train])
    data = torch.from_numpy(x).float() / 63
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(500):
            a = data[torch.randint(len(data), (512,))]
            b = (a + torch.randn_like(a) * torch.rand(len(a), 1) * 0.4).clamp(0, 1)
            raw = net(torch.cat([a, b])).flatten()
            loss = nn.functional.softplus(torch.cat([raw[:512], -raw[512:]])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            coords = torch.cartesian_prod(*[torch.arange(64)] * 3) / 63
            return net(coords).flatten().numpy()


def field(im, table):
    return cv.blur(table[index(im)], (5, 5))


@dataclass
class ColorReview:
    table: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, val, seed):
        table = colorfit(train, seed)
        return cls(table, float(max(field(im, table).max() for im in val)))

    def mask(self, im):
        return field(im, self.table) > self.limit


def coherent(mask, minimum=25):
    """Retain components covering at least one scoring window."""
    if not mask.any():
        return mask
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:, cv.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]
