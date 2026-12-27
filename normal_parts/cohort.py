"""Fit shared context networks with matched and unmatched normal patch exchanges."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .habitat import descriptor, project, proposals, select_focus, trim_options

MODES = ("mixed", "within", "scaled")


def standardize(rows):
    return rows.mean(0), rows.std(0).clamp_min(0.01)


def exchange(batch, order, within):
    # Rows in a block are drawn from one collection. Each exchange keeps the outer view.
    shuffled = batch.clone()
    if within:
        shuffled[:, :, :16] = batch[:, order, :16]
    else:
        flat = batch.flatten(0, 1)
        shuffled[:, :, :16] = flat[order, :16].reshape(*batch.shape[:2], 16)
    return shuffled


def train(banks, seed, mode, steps=1500):
    if mode not in MODES:
        raise ValueError("Invalid training comparison")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        rows = [torch.from_numpy(a) for a in banks]
        shared = standardize(torch.cat(rows))
        scales = [standardize(x) if mode == "scaled" else shared for x in rows]
        norm = [(x - mu) / sd for x, (mu, sd) in zip(rows, scales, strict=True)]
        net = nn.Sequential(
            nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        size = 512 // len(rows)
        for _ in range(steps):
            batch = torch.stack([x[torch.randint(len(x), (size,))] for x in norm])
            # Draw both permutations in every arm to keep the stream of genuine patches fixed.
            local = torch.randperm(size)
            mixed = torch.randperm(len(rows) * size)
            other = exchange(
                batch, mixed if mode == "mixed" else local, mode != "mixed"
            )
            real, fake = net(torch.cat([batch, other]).flatten(0, 1)).chunk(2)
            loss = (
                nn.functional.softplus(real).mean()
                + nn.functional.softplus(-fake).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return [(net.eval(), mu, sd) for mu, sd in scales]


@torch.no_grad()
def response(pair, x):
    tensor = torch.from_numpy(x)
    return np.mean([net((tensor - mu) / sd)[..., 0].numpy() for net, mu, sd in pair], 0)


def nearby(sub):
    return cv.dilate(np.uint8(sub), np.ones((3, 3), "B")).astype(bool)


def options(pair, sub, around, patches):
    f = np.zeros(sub.shape, "f")
    f[around] = response(pair, patches)
    return proposals(f, sub)


def outline(image, comp):
    mask = project(np.ones(image.shape[:2], bool), comp, 4)
    trimmed, isolated = trim_options(image, mask)
    return trimmed if isolated else mask


def predict(pair, sub, cut, image, prior):
    if prior.any():
        return prior
    around = nearby(sub)
    opts = options(pair, sub, around, descriptor(image)[around])
    if not opts:
        return prior
    j = select_focus([v for v, _ in opts], cut)
    return prior if j is None else outline(image, opts[j][1])
