"""Learn the extent of darkening between components using healthy photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import surface_glint as sg


def support(image, inside, bounds):
    gray, sat = cv.split(sg.channels(image))
    return inside & (gray >= bounds[0]) & (sat <= bounds[1])


def examples(base, mask, rng):
    # Advanced indexing gives private copies. Two unchanged examples per batch.
    idx = rng.integers(len(base), size=6)
    x = base[idx].astype("f")
    y = mask[idx]
    y[-2:] = 0
    factor = rng.uniform(0.08, 0.7, (6, 1, 1, 1)) * rng.uniform(0.5, 1.5, (6, 1, 1, 3))
    x += y[:, :, :, None] * (x * factor - x)
    return x, y


@torch.random.fork_rng(devices=[])
def learn(train, crop, inside, bounds, seed, *, steps=600, local=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def features(im):
        return cv.resize(
            im,
            (inside.shape[1] // 4, inside.shape[0] // 4),
            interpolation=cv.INTER_AREA,
        )

    pairs = []
    for im in train:
        im = im[crop]
        mask = support(im, inside, bounds)
        pairs.append((features(im), features(mask.astype("f"))))
    base, mask = map(np.stack, zip(*pairs, strict=True))
    if not mask.any():
        return None
    layers = []
    channels = 3
    for d in (1, 2, 4, 8, 4, 2, 1):
        radius = 1 if local else d
        layers.extend(
            [nn.Conv2d(channels, 12, 3, padding=radius, dilation=radius), nn.SiLU()]
        )
        channels = 12
    net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    def tensor(x):
        return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 128 - 1

    for _ in range(steps):
        x, y = examples(base, mask, rng)
        logits = net(tensor(x))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(y), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(im):
        z = net(tensor(features(im[crop])[None]))[0, 0].sigmoid().numpy()
        return (cv.resize(z, inside.shape[::-1]) > 0.5) & inside

    return pred


def combine(shade, predictions, limits):
    for mask, limit in zip(predictions, limits, strict=True):
        if mask.sum() <= limit or not (mask & shade).any():
            return np.zeros_like(shade)
    return np.logical_or.reduce(predictions)


def expand(previous, proposed):
    return 0 < previous < proposed


def fit(train, valid, area, shade, seed, *, audit=False):
    prepared = sg.prepare(train, valid, area)
    if prepared is None or shade is None:
        return None
    crop, inside, bounds = prepared
    if min(inside.shape) < 4 or not inside.any():
        return None
    models = [
        learn(train, crop, inside, bounds, seed, local=local) for local in (True, False)
    ]
    if any(fn is None for fn in models):
        return None
    limits = [max(fn(im).sum() for im in valid) for fn in models]

    def propose(image, region):
        result = np.zeros_like(region)
        if region[crop].any():
            result[crop] = combine(region[crop], [fn(image) for fn in models], limits)
        return result

    if audit:
        return propose, models, limits, prepared

    def revise(image, prior):
        if not prior.any():
            return prior
        region = shade(image, np.zeros_like(prior))
        if not expand(prior.sum(), region.sum()):
            return prior
        proposal = propose(image, region)
        return proposal if expand(prior.sum(), proposal.sum()) else prior

    return revise
