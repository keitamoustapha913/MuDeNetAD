"""Segment coherent color changes using healthy examples from multiple products."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_pigment import colors, palette, simulate


def support(distance):
    return cv.blur(distance, (3, 3)), cv.blur(distance, (9, 9))


def features(distance):
    """Compare color novelty at each pixel with the evidence around it."""
    x = np.log1p(distance.transpose(1, 2, 0))
    return np.concatenate([x, cv.blur(x, (3, 3)), cv.blur(x, (9, 9))], -1)


def examples(images, seed=42):
    ref = palette(images[:48])
    rng = np.random.default_rng(seed)
    rows = []
    for im in images[48:]:
        for _ in range(6):
            y, x = rng.integers(np.array(im.shape[:2]) - 47)
            crop, mask = simulate(im[y : y + 48, x : x + 48], rng)
            values = features(ref[:, colors(crop)]).reshape(-1, 9)
            ids = rng.choice(len(values), 512, replace=False)
            rows.append(np.c_[values[ids], mask.ravel()[ids]])
    return np.concatenate(rows)


@torch.random.fork_rng(devices=[])
def fit(rows, seed, steps=600):
    torch.manual_seed(seed)
    x = torch.tensor(rows, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        batch = x[torch.randint(len(x), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch[:, :9]).flatten(), batch[:, 9]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def calibrate(ref, images):
    return np.max(
        [[field.max() for field in support(ref[0, colors(im)])] for im in images],
        axis=0,
    )


def connected(mask, hot):
    _, labels = cv.connectedComponents(mask.astype("B"))
    return np.isin(labels, np.unique(labels[hot & mask]))


@torch.no_grad()
def options(ref, limits, im, models):
    code = colors(im)
    local, broad = support(ref[0, code])
    result = {}
    trigger = local > limits[0]
    hot = trigger & (broad > limits[1])
    strong = hot & (broad > 2 * limits[1])
    result["local"] = connected(local > limits[0] * 0.7, trigger)
    result["direct"] = connected(local > limits[0] * 0.7, strong)
    if not hot.any():
        for key in models:
            result[key] = result[key + "_strict"] = np.zeros_like(hot)
        return result
    x = torch.from_numpy(features(ref[:, code]))
    for key, net in models.items():
        mask = net(x)[:, :, 0].numpy() > 0
        result[key] = connected(mask, hot)
        result[key + "_strict"] = connected(mask, strong)
    return result
