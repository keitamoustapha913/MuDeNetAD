"""Learn excess occupancy from superimposed normal cells."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.grid_instances import sections


def cells(images, layout):
    xy, threshold = layout
    positions = []
    tiles = []
    areas = []
    for i, im in enumerate(images):
        for cell in sections(im, xy)[0]:
            l, t, r, b = cell
            contrast = np.ptp(im[t:b, l:r], axis=2)
            positions.append((i, cell))
            areas.append(int((contrast > threshold).sum()))
            tiles.append(cv.resize(contrast, (24, 24), interpolation=cv.INTER_AREA))
    return (
        torch.from_numpy(np.stack(tiles)).float()[:, None] / 255,
        np.array(areas),
        positions,
    )


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return self.features(x).sum((1, 2, 3)) / 16 + self.bias


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=300):
    torch.manual_seed(seed)
    net = Counter().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x, y = bank[torch.randint(len(bank), (2, 32))]
        paired = torch.maximum(x, y)
        real, fake = net(torch.cat([x, paired])).chunk(2)
        loss = F.softplus(real).mean() + F.softplus(-fake).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, tiles):
    return torch.cat([net(batch) for batch in tiles.split(128)]).numpy()


def localize(images, layout, positions, flags):
    outputs = [{}, {}]
    for (i, (l, t, r, b)), flag in zip(positions, flags, strict=True):
        if not flag:
            continue
        colored = np.ptp(images[i, t:b, l:r], axis=2) > layout[1]
        expanded = (
            cv.dilate(
                colored.astype("uint8"),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)),
            )
            > 0
        )
        for rows, mask in zip(outputs, (colored, expanded), strict=True):
            if i not in rows:
                rows[i] = np.zeros(images[i].shape[:2], bool)
            rows[i][t:b, l:r] = mask
    return outputs
