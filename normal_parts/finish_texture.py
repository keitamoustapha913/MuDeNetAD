"""Measure whether a surface is unusually smooth for its local color."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def fields(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype(
        "f"
    )
    mid = cv.GaussianBlur(small, (7, 7), 1.4)
    broad = cv.GaussianBlur(mid, (15, 15), 3.2)
    bands = []
    for a, b in [(small, mid), (mid, broad)]:
        residual = np.abs(a - b).mean(2)
        bands.append(np.log(0.1 + cv.blur(residual, (11, 11)))[::2, ::2])
    return np.dstack([cv.blur(small, (11, 11))[::2, ::2] / 128 - 1, *bands])


def fit(bank, seed, steps=400):
    x = torch.from_numpy(bank.astype("f"))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.006)
        for _ in range(steps):
            z = x[torch.randint(len(x), (1024,))]
            fake = z.clone()
            fake[:, 3:] += torch.log(0.3 + 0.55 * torch.rand((len(z), 1)))
            pred = model(torch.cat([z, fake]) + 0.02 * torch.randn((2048, 5))).flatten()
            loss = (
                nn.functional.softplus(pred[: len(z)]).mean()
                + nn.functional.softplus(-pred[len(z) :]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def maps(models, image):
    f = fields(image)
    return [-f[:, :, 3:].mean(2)] + [
        model(torch.from_numpy(f))[:, :, 0].numpy() for model in models
    ]


def peaks(field):
    return [float(cv.blur(field, (k, k)).max()) for k in (3, 7, 13)]


def mask(field, limits, shape):
    levels = np.stack([cv.blur(field, (k, k)) for k in (3, 7, 13)])
    evidence = levels - limits[:, None, None]
    if evidence.max() <= 0:
        return np.zeros(shape, bool)
    winner, y, x = np.unravel_index(evidence.argmax(), evidence.shape)
    binary = np.uint8(levels[winner] > limits[winner])
    _, labels = cv.connectedComponents(binary)
    blob = np.uint8(labels == labels[y, x])
    expanded = cv.dilate(blob, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    return (
        cv.resize(expanded.astype("f"), shape[::-1], interpolation=cv.INTER_LINEAR)
        > 0.5
    )
