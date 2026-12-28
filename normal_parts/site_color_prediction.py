"""Predict central colors and uncertainty from healthy local context."""

import numpy as np
import torch

from . import site_color_pair as pairs

NAMES = ("color_prediction_single", "color_prediction")


def fit(train, seed, steps=600):
    """Predict brightness and two color differences, with a variance for each."""
    nn = torch.nn

    def features(rows):
        return torch.from_numpy(
            np.column_stack(
                [rows[:, 7:16], rows[:, 16:] * 128, rows[:, 2] * 16]
            ).astype("f")
        )

    def target(rows):
        diff = rows[:, 4:7] - rows[:, 7:10]
        return torch.from_numpy(
            np.column_stack(
                [diff.mean(1), diff[:, 0] - diff[:, 1], diff[:, 2] - diff[:, 1]]
            ).astype("f")
        )

    x, y = features(train), target(train)
    mu = x.mean(0)
    sd = x.std(0).clip(min=1)
    sigma = y.std(0).clip(min=1)
    x = (x - mu) / sd
    y = y / sigma
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x.shape[1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 6),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(steps):
            j = torch.randint(len(x), (256,))
            mean, log = model(x[j]).chunk(2, dim=1)
            log = log.clamp(-6, 6)
            loss = ((mean - y[j]).square() * torch.exp(-log) + log).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def pred(rows):
        mean, log = model((features(rows) - mu) / sd).chunk(2, dim=1)
        error = (target(rows) / sigma - mean).square()
        return torch.sqrt((error * torch.exp(-log.clamp(-6, 6))).mean(1)).numpy()

    return pred


def learn(bank, seeds):
    """Fit three separate predictors for each start and calibrate each individually."""
    tree, train, val, td, vd = bank
    models = {}
    for seed in seeds:
        group = []
        for start in range(seed, seed + 3):
            net = fit(train, start)
            limit = max((net(train) * td).max(), (net(val) * vd).max())
            group.append((net, limit))
        models[seed] = group
    return tree, models


def scores(model, seed, rows):
    tree, groups = model
    raw = pairs.distance(tree, rows)
    ratios = np.stack(
        [raw * net(rows) / max(limit, 1e-8) for net, limit in groups[seed]]
    )
    return ratios[0], ratios.min(0)


def options(model, seed, image, prior):
    if prior.any():
        return [prior] * len(NAMES)
    rows = pairs.candidates(image)
    if not len(rows):
        return [prior] * len(NAMES)
    return [
        pairs.outline(image, rows[p.argmax()]) if p.max() > 1 else prior
        for p in scores(model, seed, rows)
    ]
