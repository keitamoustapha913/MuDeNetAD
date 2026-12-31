"""Predict normal brightness and uncertainty from rings excluding the center."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .surface_glint import channels


def context(pair, *, wide=False):
    image = pair.astype("f")
    features = []
    for width in (13, 21, 31) if wide else (5, 11, 21):
        ring = np.ones((width, width), "B")
        ring[1:-1, 1:-1] = 0
        mean = cv.filter2D(image, -1, ring.astype("f") / ring.sum(dtype="f"))
        features.extend((mean, cv.erode(image, ring), cv.dilate(image, ring)))
    return np.dstack(features)


def examples(image, inside, bounds, *, wide=False):
    pair = channels(image)
    gray, sat = cv.split(pair)
    exposed = (gray >= bounds[0]) & (sat <= bounds[1]) & inside
    return context(pair, wide=wide), gray.astype("f"), exposed


def train_model(samples, seed, steps):
    rows = torch.from_numpy(np.concatenate(samples))
    features = rows[:, :-1]
    mu = features.mean(0)
    sd = features.std(0).clamp_min(1)
    x = (features - mu) / sd
    # The first feature is mean brightness on the smallest ring.
    y = rows[:, -1] - features[:, 0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(y), (512,))
            bias, scale = net(x[i]).unbind(1)
            scale = nn.functional.softplus(scale) + 0.5
            # Laplace likelihood penalizes both errors and excessive uncertainty.
            loss = ((bias - y[i]).abs() / scale + scale.log()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, mu, sd


def learn(train, crop, inside, bounds, seed, *, wide=False, steps=1600):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        x, g, m = examples(im[crop], inside, bounds, wide=wide)
        y, u = np.where(m)
        if not len(y):
            continue
        j = rng.integers(len(y), size=384)
        samples.append(np.column_stack([x[y[j], u[j]], g[y[j], u[j]]]))
    if not samples:
        return None
    net, mu, sd = train_model(samples, seed, steps)

    @torch.no_grad()
    def score(im, *, control=False):
        a, g, m = examples(im[crop], inside, bounds, wide=wide)
        bias, scale = net((torch.from_numpy(a[m]) - mu) / sd).unbind(1)
        residual = (g[m] - a[m, 0] - bias.numpy()).clip(0)
        z = np.zeros_like(g)
        z[m] = residual / (nn.functional.softplus(scale) + 0.5).numpy()
        result = cv.blur(z, (5, 5)), m
        if not control:
            return result
        z[m] = residual
        return result, (cv.blur(z, (5, 5)), m)

    return score
