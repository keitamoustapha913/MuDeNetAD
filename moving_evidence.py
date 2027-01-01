"""Estimate how much of a learned recurring appearance survives in a crop."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.mobile_parts import gray_grid, ranked
from normal_parts.patch_search import deviation

SIDE = 24
SPARES = 8


def candidates(image, search):
    view = gray_grid(image)
    field = cv.filter2D(view, -1, search.kernel)
    if search.floor > 0:
        field /= deviation(view, len(search.kernel)) + search.floor
    points = ranked(
        field, len(search.kernel) // 2, search.count + SPARES - 1, image.shape
    )
    if not np.isfinite(points).all():
        raise ValueError("Insufficient proposals")
    r = round(search.outer * max(image.shape[:2]) / 192)
    tiles = []
    for x, y, _ in points:
        patch = cv.getRectSubPix(image, (4 * r + 1, 4 * r + 1), (float(x), float(y)))
        tiles.append(cv.resize(patch, (SIDE, SIDE), interpolation=cv.INTER_AREA))
    return points, np.stack(tiles)


def tensor(tiles):
    return torch.as_tensor(np.asarray(tiles)).movedim(-1, -3).float() / 127.5 - 1


def mix(positive, negative, noise):
    alpha = F.interpolate(
        noise, size=(SIDE, SIDE), mode="bilinear", align_corners=False
    )
    alpha = (4 * alpha).sigmoid()
    return positive * alpha + negative * (1 - alpha), alpha


@torch.random.fork_rng(devices=[])
def fit(bank, k, seed, partial, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 20, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(20 * 6 * 6, 64),
        nn.SiLU(),
        nn.Linear(64, 36),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        rows = torch.randint(len(bank), (64,))
        positives = bank[rows, torch.randint(k, (64,))]
        negatives = bank[rows, k + torch.randint(bank.shape[1] - k, (64,))]
        noise = torch.randn(64, 1, 4, 4)
        switch = torch.rand(64, 1, 1, 1) > 0.5
        full = torch.where(switch, positives, negatives)
        target = switch.float().expand(-1, 1, SIDE, SIDE)
        mixed, mask = mix(positives, negatives, noise)
        if partial:
            full = torch.cat((full[:32], mixed[32:]))
            target = torch.cat((target[:32], mask[32:]))
        turns = int(torch.randint(4, ()))
        x = full.rot90(turns, (-1, -2))
        y = target.rot90(turns, (-1, -2))
        if torch.rand(()) > 0.5:
            x, y = x.flip(-1), y.flip(-1)
        logits = net(x)
        loss = F.binary_cross_entropy_with_logits(logits, F.avg_pool2d(y, 4).flatten(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def strengths(net, bank):
    x = bank.flatten(0, 1)
    outputs = []
    for batch in x.split(256):
        results = [net(batch.rot90(t, (-1, -2))).sigmoid().mean(1) for t in range(4)]
        outputs.append(torch.stack(results).mean(0))
    return torch.cat(outputs).reshape(bank.shape[:2]).numpy()


def ordered(values, k):
    return np.sort(values, axis=1)[:, -k - 1 :][:, ::-1]


def decisions(valid, observed, k):
    healthy = ordered(valid, k)
    test = ordered(observed, k)
    weakest = healthy[:, -2].min()
    strongest = healthy[:, -1].max()
    return (
        [float(weakest), float(strongest)],
        test[:, -2] < weakest,
        test[:, -1] > strongest,
    )
