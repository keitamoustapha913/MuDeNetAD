"""Learn whether the appearance of a patch fits its surrounding material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def features(im):
    x = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    detail = cv.resize(
        abs(g - cv.blur(g, (7, 7))), x.shape[1::-1], interpolation=cv.INTER_AREA
    )
    b, g, r = cv.split(x)
    a = np.dstack([g / 64, (r - g) / 32, (g - b) / 32, np.log1p(detail)])
    a = np.dstack([a, a * a])

    def stats(v):
        mu = v[:, :, :4]
        return np.dstack([mu, np.sqrt((v[:, :, 4:] - mu * mu).clip(0))])

    center = cv.blur(a, (5, 5))
    outer = cv.blur(a, (17, 17))
    ring = (289 * outer - 25 * center) / 264
    pos = np.indices(x.shape[:2], dtype="f").transpose(1, 2, 0) / np.float32(
        x.shape[:2]
    )
    return np.dstack(
        [stats(center), *[np.cos(pos * np.pi * k) for k in (1, 2, 4, 8)], stats(ring)]
    )


def fit(bank, seed, steps=1400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(bank.shape[-1], 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            good = bank[torch.randint(len(bank), (512,))]
            bad = good.clone()
            bad[:, :8] = good.roll(1, 0)[:, :8]
            pos, neg = net(torch.cat([good, bad])).chunk(2)
            loss = (nn.functional.softplus(pos) + nn.functional.softplus(-neg)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def train_models(train, seeds=(42, 7), *, widths=(16, 24)):
    rng = np.random.default_rng(42)
    rows = []
    for im in train:
        a = features(im).reshape(-1, 24)
        rows.append(a[rng.integers(len(a), size=1024)])
    x = torch.from_numpy(np.concatenate(rows))
    mu = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mu) / scale
    return (
        mu,
        scale,
        {(width, s): fit(x[:, :width], s) for width in widths for s in seeds},
    )


@torch.no_grad()
def fields(im, models):
    mu, scale, nets = models
    x = (torch.from_numpy(features(im)) - mu) / scale
    return {key: net(x[:, :, : key[0]]).numpy()[:, :, 0] for key, net in nets.items()}


def proposals(a, shape):
    _, labels = cv.connectedComponents(np.uint8(a > 0))
    mass = np.bincount(labels.ravel(), weights=a.clip(0).ravel())
    mass[0] = 0
    j = mass.argmax()
    if not j:
        return 0.0, None
    return float(mass[j]), cv.resize(np.float32(labels == j), shape[::-1]) > 0.5
