"""Find similarly sized regions that predict one another in healthy photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .constellation import chroma


def regions(images, response=chroma):
    """Estimate persistent color occupancy on the fitting split only."""
    color = np.stack([response(im) for im in images])
    cut = cv.threshold(np.vstack(color), 0, 1, cv.THRESH_OTSU)[0]
    active = color > cut
    rate = np.uint8(active.mean(0) * 255)
    mask = cv.threshold(rate, 0, 1, cv.THRESH_OTSU)[1]
    count, labels, _, centers = cv.connectedComponentsWithStats(mask)
    if count != 3:
        return None
    parts = [labels == i for i in (1, 2)]
    sizes = np.stack([active[:, part].sum(1) for part in parts], axis=1)
    low, high = np.percentile(sizes, [5, 95], axis=0)
    if low.max() > high.min():
        return None
    return parts, int(np.abs(centers[1] - centers[2]).argmax())


def describe(images, parts):
    features = []
    for part in parts:
        pixels = images[:, part].astype("f")
        features.append(np.column_stack([pixels.mean(1), pixels.std(1)]))
    return np.stack(features, axis=1)


def skill(train, held, seed):
    """Compare a shared bidirectional predictor with each region's own mean."""
    pooled = train.reshape(-1, train.shape[-1])
    center, scale = pooled.mean(0), pooled.std(0).clip(1)
    x, y = [
        torch.as_tensor((a - center) / scale, dtype=torch.float32)
        for a in (train, held)
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = x.shape[-1]
        net = nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, d))
        opt = torch.optim.Adam(net.parameters(), lr=0.015)
        for _ in range(120):
            loss = (net(x) - x.flip(1)).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            error = (net(y) - y.flip(1)).square().mean((0, 2))
            base = (y - x.mean(0)).square().mean((0, 2)).flip(0)
            return torch.where(base > 0, 1 - error / base, 0).numpy()


def downsample(train):
    h, w = train[0].shape[:2]
    return np.stack(
        [
            cv.resize(
                im,
                (max(1, round(w / 8)), max(1, round(h / 8))),
                interpolation=cv.INTER_AREA,
            )
            for im in train
        ]
    )


def discover_axis(train, seed, response=chroma):
    if len(train) < 8:
        return None
    grid = downsample(train)
    held = np.arange(len(grid)) % 5 == 0
    pair = regions(grid[~held], response)
    if pair is None:
        return None
    parts, axis = pair
    features = describe(grid, parts)
    if (skill(features[~held], features[held], seed) > 0).all():
        return axis
    return None
