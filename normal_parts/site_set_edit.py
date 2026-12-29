"""Learn to infer edits to unordered sets of healthy part embeddings."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_correspond as sets
from .site_partial_component import candidates


def observations(model, images):
    rows, crops = candidates(model, images)
    codes = sets.embed(model.encoders[0][0], crops)
    return rows, codes, rows[:, :, 0] > model.population.cutoff


class EditNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16))
        self.classify = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4))
        self.locate = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, active):
        h = self.encode(x)
        total = (h * active[..., None]).sum(1)
        context = total[:, None].expand_as(h)
        logits = self.locate(torch.cat([h, context - h], -1)).squeeze(-1)
        return self.classify(total), logits.masked_fill(~active, -torch.inf)


def simulate(x, batch):
    n, k, _ = x.shape
    intact = x[torch.randint(n, (batch,))]
    donor = x.flatten(0, 1)[torch.randint(n * k, (batch, 1))]
    groups = torch.cat([intact, donor], 1).repeat(4, 1, 1)
    active = torch.ones((4, batch, k + 1), dtype=torch.bool)
    active[:2, :, -1] = False
    omitted = torch.randint(k, (batch,))
    active[1, torch.arange(batch), omitted] = False
    active[3, torch.arange(batch), omitted] = False
    return groups, active.flatten(0, 1)


@torch.random.fork_rng(devices=[])
def fit(codes, seed, *, shuffle=False, steps=500):
    torch.manual_seed(seed)
    x = torch.from_numpy(codes)
    n, k, d = x.shape
    perm = torch.randperm(n * k)
    if shuffle:
        x = x.reshape(-1, d)[perm].view(n, k, d)
    net = EditNet(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    b = 64
    labels = torch.arange(4).repeat_interleave(b)
    inserted = torch.full((2 * b,), k)
    for _ in range(steps):
        logits, point = net(*simulate(x, b))
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(
            point[2 * b :], inserted
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, codes, active):
    logits, point = net(torch.from_numpy(codes), torch.from_numpy(active))
    return logits.numpy(), point.numpy()


def classify(net, validation, test, k, *, direct=True):
    """Compare replacement with intact only if the expected count is present."""
    _, v, ok = validation
    _, codes, active = test
    logits, _ = infer(net, v, ok)
    limit = max(0.0, float((logits[:, 3] - logits[:, 0])[ok.sum(1) == k].max()))
    logits, point = infer(net, codes, active)
    change = logits[:, 3] - logits[:, 0] > limit
    size = active.sum(1)
    if direct:
        labels = np.select([size < k, size > k, change], [1, 2, 3], 0)
    else:
        labels = logits.argmax(1)
        labels[(labels == 3) & ~change] = 0
    return labels, point


def plausible(scores, active):
    """Mark every candidate more likely than a uniform guess."""
    if not active.any():
        return active.copy()
    prob = torch.from_numpy(scores).softmax(0).numpy()
    return active & (prob >= 1 / active.sum())


def library(images, observed, k, side):
    import cv2 as cv

    rows, codes, _ = observed
    crops = []
    for im, row in zip(images, rows, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        crops.extend(
            cv.getRectSubPix(gray, (side, side), (float(u), float(v)))
            for _, u, v in row[:k]
        )
    return np.stack(crops), codes[:, :k].reshape(-1, codes.shape[-1])


def shape(bank, code):
    import cv2 as cv

    crops, codes = bank
    ids = np.argsort(np.square(codes - code).sum(1))[:64]
    median = np.median(crops[ids], axis=0).astype("B")
    _, mask = cv.threshold(median, 0, 1, cv.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]])
    return mask != int(border.mean() > 0.5)
