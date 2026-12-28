"""Train a shared segmenter on maps of agreement with healthy references."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_rerank import conditional


def evidence(model, grid):
    d = model.distances(grid)
    near, far = model.context(d)
    total = d.sum((0, 1), dtype="d") - d
    all_ids = np.argpartition(total, 15, axis=-1)[..., :16]
    raw = np.partition(d, 3, axis=-1)[..., :4].mean(-1)
    return np.log1p(np.stack([raw, *[conditional(d, i) for i in (all_ids, near, far)]]))


def exchange(a, b, rng, move):
    h, w = a.shape[:2]
    y, x = np.indices((h, w))
    cy, cx = rng.integers([h, w])
    ry, rx = rng.uniform(1, 6, 2)
    theta = rng.uniform(0, np.pi)
    s, c = np.sin(theta), np.cos(theta)
    u = ((y - cy) * c + (x - cx) * s) / ry
    v = ((x - cx) * c - (y - cy) * s) / rx
    mask = u * u + v * v <= 1
    if move:
        donor = np.roll(b, rng.integers(1, [h, w]), axis=(0, 1))
    else:
        donor = b
    return np.where(mask[..., None], donor, a), mask


def samples(model, val, seed=152):
    if len(val) < 2:
        raise ValueError("Need two healthy images")
    rng = np.random.default_rng(seed)
    clean = np.stack([evidence(model, g) for g in val])
    fields = list(clean)
    targets = [np.zeros_like(clean[0, 0]) for _ in val]
    for i, grid in enumerate(val):
        for move in [False, True, True]:
            other = val[(i + rng.integers(1, len(val))) % len(val)]
            edited, mask = exchange(grid, other, rng, move)
            fields.append(evidence(model, edited))
            targets.append(mask)
    return (
        clean,
        torch.from_numpy(np.stack(fields)),
        torch.from_numpy(np.stack(targets).astype("f")),
    )


def fit(groups, seed, *, local=False, steps=300):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(steps):
            _, images, targets = groups[i % len(groups)]
            ids = torch.randint(len(images), (16,))
            x, y = images[ids], targets[ids]
            if local:
                x = x[:, :1].expand_as(x)
            if i % 2:
                x, y = x.flip(-1), y.flip(-1)
            if i % 4 < 2:
                x, y = x.flip(-2), y.flip(-2)
            z = net(x)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, y, pos_weight=torch.tensor(4.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(x, nets):
    z = torch.from_numpy(x)
    out = [x[:, 0], x[:, 1]]
    for net, local in nets:
        out.append(net(z[:, :1].expand_as(z) if local else z)[:, 0].numpy())
    return np.stack(out, axis=1)


def calibrate(clean):
    return np.quantile(clean.max((2, 3)), 0.95, axis=0), np.quantile(
        clean, 0.995, axis=(0, 2, 3)
    )


def masks(s, limits, shape):
    gate, cut = limits
    for field, active, threshold in zip(s, s.max((1, 2)) > gate, cut, strict=True):
        if not active:
            yield np.zeros(shape, bool)
        else:
            yield (
                cv.resize(field, shape[::-1], interpolation=cv.INTER_LINEAR) > threshold
            )
