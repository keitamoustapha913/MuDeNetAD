"""Learn missing-part masks from local texture sampled around healthy landmarks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .landmark_targets import correspondence
from .role_context import fit_field, pairs, patches
from .vacancy import connected, descriptors

METHODS = ("texture_mean", "texture_prediction", "texture_centered")
STRIDE = 3


def features(im):
    x = im.astype("f") / 255
    avg = cv.blur(x, (11, 11))
    std = np.sqrt(np.maximum(cv.blur(x * x, (11, 11)) - avg * avg, 0))
    return np.concatenate([x, avg, std], 2)


@torch.random.fork_rng(devices=[])
def classifier(images, points, radius, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    h, w = images.shape[1:3]
    data = []
    for im, pts in zip(images, points, strict=True):
        a = features(im)
        idx = rng.integers(h * w, size=256)
        u, v = (
            np.int32(
                pts[rng.integers(len(pts), size=256)]
                + rng.normal(size=(256, 2)) * radius * 0.55
            )
            .clip([0, 0], [w - 1, h - 1])
            .T
        )
        data.append(np.stack([a.reshape(-1, 9)[idx], a[v, u]]))
    z = torch.tensor(np.concatenate(data, 1))
    mean = z.mean((0, 1))
    sd = z.std((0, 1)).clamp_min(0.01)
    z = (z - mean) / sd
    net = nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(400):
        pred = net(z[:, torch.randint(z.shape[1], (512,))])
        loss = (
            nn.functional.softplus(pred[0]).mean()
            + nn.functional.softplus(-pred[1]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def field(im):
        return (
            net((torch.tensor(features(im)[::STRIDE, ::STRIDE]) - mean) / sd)
            .squeeze(-1)
            .sigmoid()
            .numpy()
        )

    return field


def targets(vacancy, field, points, radius):
    size = round(radius / STRIDE * 0.4) | 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    clean = cv.morphologyEx(field, cv.MORPH_OPEN, kernel)
    axis = np.linspace(-0.48, 0.48, 32) * abs(vacancy.coords[0, 0, 0])
    grid = np.stack(np.meshgrid(axis, axis), -1)
    return np.stack(
        [
            cv.remap(clean, np.float32((grid + p) / STRIDE), None, cv.INTER_LINEAR)
            for p in points
        ]
    )


def learn(images, rows, vacancy, fields, models, seed):
    active = [r for r, model in enumerate(models) if model[2] > 0.5]
    if not active:
        return {}
    radius = float(rows["radius"]) / vacancy.scale.mean()
    points = rows["train"][:, :-1, :2]
    score = classifier(images, points, radius, seed)
    ordered = correspondence(points)
    crops = np.stack(
        [patches(vacancy, f, a) for f, a in zip(fields, ordered, strict=True)]
    )
    masks = np.stack(
        [
            targets(vacancy, score(im), a, radius)
            for im, a in zip(images, ordered, strict=True)
        ]
    )
    return {r: fit_field((pairs(crops, r)[0], masks[:, r]), seed) for r in active}


def proposals(vacancy, models, im, visible, role, center, fallback):
    if role not in models:
        return (fallback,) * len(METHODS)
    predict, prior = models[role]
    x = patches(vacancy, vacancy.score(descriptors(im)), visible).mean(0)
    prediction = predict(x[None])[0]
    half = abs(vacancy.coords[0, 0, 0]) * 0.48
    grid = np.float32((vacancy.coords / half + 1) * (len(prior) - 1) / 2)

    def project(values, recenter):
        local = connected(
            cv.remap(values, grid, None, cv.INTER_LINEAR), 0.5, vacancy.coords
        )
        if local is None:
            return fallback
        origin = center - vacancy.coords[local].mean(0) if recenter else center
        return vacancy.project(im.shape[:2], origin, local)

    return project(prior, True), project(prediction, False), project(prediction, True)
