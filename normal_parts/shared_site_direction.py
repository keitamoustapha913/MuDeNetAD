"""Predict the expected extension side from the body alone."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_site_bends import strength
from .shared_site_completion import inputs


def bodies(items):
    return inputs([b * g.astype("f") / 255 for b, g, _ in items])


@torch.random.fork_rng(devices=[])
def fit(x, ends, seed, steps=300):
    torch.manual_seed(seed)
    y = strength(ends).argmax(1)
    net = nn.Sequential(nn.Linear(x.size(1), 64), nn.SiLU(), nn.Linear(64, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(y), (96,))
        loss = F.cross_entropy(net(x[ids]), y[ids]) + F.cross_entropy(
            net(x[ids].flip(1)), 1 - y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def measure(x, ends, direction, detector, gray):
    n, _, _, h, w = ends.shape
    idx = torch.arange(n)
    flip = (direction(x) + direction(x.flip(1)).flip(1)).argmax(1)
    response = strength(ends)
    visible = response.argmax(1)
    logits = detector(ends.flatten(0, 1)).reshape(n, 2, -1)
    damage = logits[:, :, 1:3].amax(2) - logits[:, :, 0]
    mono = gray(ends[:, :, :1].expand_as(ends).flatten(0, 1)).reshape(n, 2, -1)
    gray_damage = mono[:, :, 1:3].amax(2) - mono[:, :, 0]
    masks = logits[:, :, 3:].reshape(n, 2, h, w) > 0
    result = {}
    for name, side in (("visible", visible), ("body", flip)):
        signal = ends[idx, side].amin(1)
        center = signal[:, h // 2 - 3 : h // 2 + 4].amax(1)
        # Compare straight support with the strongest response off the axis.
        away = signal.clone()
        away[:, h // 2 - 3 : h // 2 + 4] = 0
        for key, score in (
            ("network", damage[idx, side]),
            ("gray", gray_damage[idx, side]),
            ("agree", torch.minimum(damage[idx, side], gray_damage[idx, side])),
            ("weak", -response[idx, side]),
            ("contrast", (away.amax(1) - center).mean(1)),
        ):
            result[name + "_" + key] = (
                score.numpy(),
                side.numpy(),
                masks[idx, side].numpy(),
            )
    return result


def compare(values, reference):
    result = {}
    for name, (score, flip, mask) in values.items():
        result[name] = (score - reference[name][0].max(), flip, mask)
    for prefix in ("body", "visible"):
        color, flip, mask = result[prefix + "_network"]
        mono = result[prefix + "_gray"][0]
        result[prefix + "_strict"] = (np.minimum(color, mono), flip, mask)
    return result


def consensus(first, second):
    """Both independently fitted checks must flag the same end of the same part."""
    score, flip, mask = first
    other_score, other_flip, _ = second
    return (
        np.where(flip == other_flip, np.minimum(score, other_score), -np.inf),
        flip,
        mask,
    )
