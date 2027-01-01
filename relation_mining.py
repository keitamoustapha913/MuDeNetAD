"""Refine a shared classifier using extreme but intact normal contexts."""

import copy

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from normal_parts.data import read
from texture_relation import exchange, neighborhoods, scores


def select(field, count):
    response = cv.GaussianBlur(field, (0, 0), 2 / 3)
    y, x = np.nonzero(response == cv.dilate(response, np.ones((9, 9), "B")))
    i = np.argsort(-response[y, x], kind="stable")[:count]
    return y[i], x[i]


def mine(roots, fits, seed):
    rng = np.random.default_rng(seed)
    rows = {s: [] for s in fits}
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for index in rng.permutation(len(paths))[:32]:
            grid = neighborhoods(read(paths[index]))
            draw = rng.integers(grid.shape[0] * grid.shape[1], size=8)
            random = grid.reshape(-1, 3, 6)[draw]
            for s, model in fits.items():
                field = scores(grid, model)["both"]
                hard = grid[select(field, len(draw))]
                rows[s].append(np.stack([random[: len(hard)], hard]))
    return {s: np.concatenate(parts, axis=1) for s, parts in rows.items()}


def refine(model, clean, extra, seed, steps=200):
    center, scale, models = model
    net = copy.deepcopy(models["both"][1]).train()
    original = (torch.as_tensor(clean) - center) / scale
    x = torch.stack([original, exchange(original)]).reshape(2, -1, 18)
    neg = ((torch.as_tensor(extra) - center) / scale).reshape(-1, 18)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (512,), generator=rng)
        draw = torch.randint(len(neg), (64,), generator=rng)
        positive = net(x[1, ids]).flatten()
        negative = net(torch.cat([x[0, ids], neg[draw]])).flatten()
        loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()
