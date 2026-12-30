"""Predict a missing part's foreground field from the surviving parts alone."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .landmark_targets import correspondence
from .vacancy import connected, descriptors


def patches(vacancy, field, points):
    # Bound context by the learned spacing, independently of the missing point.
    half = abs(vacancy.coords[0, 0, 0])
    axis = np.linspace(-half * 0.48, half * 0.48, 32)
    coords = np.stack(np.meshgrid(axis, axis), -1)
    return np.stack(
        [
            cv.remap(
                field,
                np.float32((coords + p) * vacancy.scale - 0.5),
                None,
                cv.INTER_LINEAR,
            )
            for p in points
        ]
    )


def pairs(crops, role):
    visible = np.delete(crops, role, axis=1)
    return visible.mean(1), crops[:, role]


@torch.random.fork_rng(devices=[])
def fit_field(train, seed):
    torch.manual_seed(seed)
    x, y = map(torch.as_tensor, train)
    origin, prior = x.mean(0), y.mean(0)
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(x[0].numel(), 32),
        nn.SiLU(),
        nn.Linear(32, y[0].numel()),
        nn.Unflatten(1, y.shape[1:]),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(160):
        idx = torch.randint(len(x), (64,))
        loss = (net(x[idx] - origin) + prior - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(context):
        return (net(torch.as_tensor(context) - origin) + prior).numpy().clip(0, 1)

    return predict, prior.numpy()


def regressor(train, validation, seed):
    predict, prior = fit_field(train, seed)
    held, actual = validation
    gain = ((prior - actual) ** 2 - (predict(held) - actual) ** 2).mean((1, 2))
    baseline = ((prior - actual) ** 2).mean()
    return predict, prior, float(gain.mean() / baseline) if baseline else 0.0


def learn(vacancy, rows, fields, validation, seed):
    ordered = correspondence(rows["train"][:, :-1, :2])
    centers = ordered.mean(0)
    held = [
        a[linear_sum_assignment(cdist(centers, a))[1]] for a in rows["val"][:, :-1, :2]
    ]

    def extract(data, positions):
        return np.stack(
            [patches(vacancy, f, p) for f, p in zip(data, positions, strict=True)]
        )

    train = extract(fields, ordered)
    check = extract((vacancy.score(descriptors(im)) for im in validation), held)
    return [
        regressor(pairs(train, r), pairs(check, r), seed) for r in range(len(centers))
    ]


def proposals(vacancy, models, im, visible, role, center, fallback):
    predict, prior, explained = models[role]
    if explained <= 0.5:
        return fallback, fallback
    context = patches(vacancy, vacancy.score(descriptors(im)), visible).mean(0)
    field = predict(context[None])[0]
    half = abs(vacancy.coords[0, 0, 0]) * 0.48
    grid = np.float32((vacancy.coords / half + 1) * (len(field) - 1) / 2)

    def project(values):
        full = cv.remap(values, grid, None, cv.INTER_LINEAR)
        local = connected(full, 0.5, vacancy.coords)
        return (
            fallback if local is None else vacancy.project(im.shape[:2], center, local)
        )

    return project(prior), project(field)
