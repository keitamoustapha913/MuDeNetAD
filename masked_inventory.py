"""Predict local appearance counts from a normal product's other regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRID = 4
SIDE = 8
TYPES = 32
BLOCKS = GRID**2


def patches(image):
    # Group the patch grid by region before pooling. No patch spans two regions.
    side = GRID * SIDE
    x = (
        cv.resize(image, (4 * side, 4 * side), interpolation=cv.INTER_AREA).astype("f")
        / 255
    )
    mean = cv.resize(x, (side, side), interpolation=cv.INTER_AREA)
    var = cv.resize(x * x, (side, side), interpolation=cv.INTER_AREA) - mean * mean
    features = np.concatenate((mean, np.sqrt(var.clip(0))), axis=2)
    return torch.from_numpy(
        features.reshape(GRID, SIDE, GRID, SIDE, 6)
        .transpose(0, 2, 1, 3, 4)
        .reshape(BLOCKS, SIDE**2, 6)
    )


def vocabulary(samples, seed):
    data = samples.reshape(-1, 6)
    generator = torch.Generator().manual_seed(seed)
    x = data[torch.randint(len(data), (32768,), generator=generator)]
    centers = x[:TYPES].clone()
    for _ in range(20):
        labels = torch.cdist(x, centers).argmin(1)
        n = labels.bincount(minlength=TYPES)
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        centers = torch.where(n[:, None] > 0, sums / n[:, None].clamp_min(1), centers)
    return centers


def encode(samples, centers):
    x = samples.reshape(-1, 6)
    ids = torch.cat([torch.cdist(chunk, centers).argmin(1) for chunk in x.split(8192)])
    return ids.reshape(*samples.shape[:-1])


def inventory(labels):
    return F.one_hot(labels, TYPES).float().mean(-2)


class Context(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.register_buffer("center", counts.mean(0))
        self.register_buffer(
            "spread", counts.std(0, unbiased=False).clamp_min(1 / SIDE**2)
        )
        self.register_buffer(
            "base",
            ((counts.sum(0) * SIDE**2 + 1) / (len(counts) * SIDE**2 + TYPES)).log(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(BLOCKS * TYPES, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU()
        )
        self.decoder = nn.Parameter(torch.randn(BLOCKS, 48, TYPES) * 0.05)

    def forward(self, counts, hidden):
        x = (counts - self.center) / self.spread
        x = x.masked_fill(F.one_hot(hidden, BLOCKS).bool()[..., None], 0)
        z = self.encoder(x.flatten(1))
        return self.base[hidden] + torch.bmm(z[:, None], self.decoder[hidden]).squeeze(
            1
        )


@torch.random.fork_rng(devices=[])
def train(counts, seed, steps=600):
    torch.manual_seed(seed)
    model = Context(counts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(steps):
        rows = torch.randint(len(counts), (128,))
        hidden = torch.randint(BLOCKS, (128,))
        logits = model(counts[rows], hidden)
        loss = F.cross_entropy(logits, counts[rows, hidden])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def logits_for_all(model, counts):
    batch = len(counts)
    hidden = torch.arange(BLOCKS).repeat(batch)
    return (
        model(counts.repeat_interleave(BLOCKS, 0), hidden)
        .reshape(batch, BLOCKS, TYPES)
        .log_softmax(-1)
    )


def unpack(grid):
    return (
        grid.reshape(-1, GRID, GRID, SIDE, SIDE)
        .transpose(2, 3)
        .reshape(-1, GRID * SIDE, GRID * SIDE)
    )


def fields(model, labels, *, inverse=None):
    counts = inventory(labels)
    cond = logits_for_all(model, counts)
    base = model.base.expand_as(cond)
    loc = -base.gather(2, labels)
    full = -cond.gather(2, labels)
    values = torch.stack((loc, full, full - loc), 1)
    if inverse is not None:
        values = values.flatten(2)[:, :, inverse].reshape_as(values)
    grid = unpack(values).reshape(len(labels), 3, GRID * SIDE, GRID * SIDE)
    return F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).numpy()


def validation(model, labels):
    counts = inventory(labels)
    cond = logits_for_all(model, counts)
    loss = -(counts * cond).sum(-1)
    base = -(counts * model.base).sum(-1)
    shuffled = -(counts * cond.roll(1, 0)).sum(-1)
    return [
        float(v.mean())
        for v in (
            base,
            loss,
            shuffled,
            (loss < shuffled).float() + 0.5 * (loss == shuffled).float(),
        )
    ]
