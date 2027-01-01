"""Estimate local surprise by contrasting intact normal observations with perturbations."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def observe(image):
    small = cv.resize(
        image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    ).astype("f")
    b, g, r = cv.split(small)
    gray = (b + g + r) / 3
    planes = []
    for width in (3, 9):

        def avg(x, w=width):
            return cv.blur(x, (w, w))

        mean = avg(gray)
        deviation = np.sqrt((avg(gray**2) - mean**2).clip(0))
        planes.extend(
            [
                mean,
                avg(b - g),
                avg(r - g),
                deviation,
                avg(np.abs(gray - cv.blur(gray, (3, 3)))),
            ]
        )
    return torch.from_numpy(np.stack(planes, -1))


def distort(x):
    rows, dim = x.shape
    scale = 2 ** (torch.rand(rows, 1) * 4 - 1)
    shift = torch.randn(rows, dim // 2) * scale
    keep = torch.rand_like(shift) > 0.5
    noise = shift.masked_fill(keep, 0).repeat(1, 2)
    return x + noise


class ContextDensity(nn.Module):
    def __init__(self, train, local):
        super().__init__()
        # A scale floor keeps nearly constant measurements finite.
        floor = torch.tensor([2.0, 0.5, 0.5, 1.0, 0.5] * 2)
        dims = 0 if local else (0, 1, 2)
        self.register_buffer("center", train.mean(dims))
        self.register_buffer("scale", train.std(dims, unbiased=False).maximum(floor))
        self.head = nn.Sequential(
            nn.Linear(10, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def normalize(self, x):
        return (x - self.center) / self.scale

    def forward(self, x):
        return self.head(self.normalize(x)).squeeze(-1)


@torch.random.fork_rng(devices=[])
def fit(train, seed, local=True, steps=700):
    torch.manual_seed(seed)
    model = ContextDensity(train, local)
    bank = model.normalize(train).reshape(-1, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (1024,))]
        real, fake = model.head(torch.cat((x, distort(x)))).chunk(2)
        loss = F.softplus(real).mean() + F.softplus(-fake).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def maps(model, views):
    for batch in views.split(8):
        for field in model(batch).numpy():
            yield cv.blur(field, (3, 3))


def select(field, peak, level):
    if field.max() <= peak:
        return np.zeros(field.shape, bool)
    _, labels = cv.connectedComponents((field > level).astype("uint8"))
    keep = np.zeros(labels.max() + 1, bool)
    keep[labels[field > peak]] = True
    keep[0] = False
    return keep[labels]


def calibrate(model, valid):
    fields = np.stack(list(maps(model, valid)))
    return float(fields.max()), float(np.quantile(fields, 0.995))


def project(mask, shape):
    return (
        cv.resize(mask.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )
