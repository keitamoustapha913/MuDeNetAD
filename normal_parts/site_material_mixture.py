"""Learn which colors recur within a material, weighting pixels by membership."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_material_codes as codes
from .site_material_presence import hue


def channels(image):
    angle = hue(image).astype("f") * (np.pi / 90)
    return np.stack([np.cos(angle), np.sin(angle)], -1)


@torch.random.fork_rng(devices=[])
def fit(samples, seed, steps=500):
    """Favor confident assignments and a diverse mixture in each healthy image."""
    torch.manual_seed(seed)
    x = torch.from_numpy(samples)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(steps):
        batch = x[torch.randint(len(x), (16, 1)), torch.randint(x.shape[1], (16, 128))]
        p = net(batch).softmax(-1)
        uncertainty = torch.special.entr(p.clamp_min(1e-8)).sum(2).mean()
        diversity = torch.special.entr(p.mean(1).clamp_min(1e-8)).sum(1).mean()
        loss = uncertainty - diversity
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def fractions(model, values, weights):
    net, mean, std = model
    result = []
    for start in range(0, len(values), 16):
        x = torch.from_numpy(values[start : start + 16])
        p = net((x - mean) / std).softmax(-1).numpy()
        w = weights[start : start + 16]
        weighted = np.einsum("ijk,ij->ik", p, w)
        result.append(weighted / w.sum(1, keepdims=True).clip(1))
    return np.concatenate(result)


def limits(train, val):
    floor = np.minimum(train.min(0), val.min(0))
    return np.where(floor >= 0.02, floor / 2, 0)


def membership(model, batch):
    return np.concatenate(
        [
            codes.encode(
                model, np.stack([codes.patches(im) for im in batch[i : i + 16]])
            )
            for i in range(0, len(batch), 16)
        ]
    )


def outline(prob, parts, shape):
    mask = np.zeros(shape, bool)
    for region, code in parts:
        support = cv.dilate(region.astype("B"), np.ones((7, 7), "B"))
        mask |= cv.resize(support * prob[:, :, code], shape[::-1]) > 0.5
    return mask


def inspect(images, colors, seed, *, weighted=True):
    features = np.stack([codes.patches(im) for im in images[0][::6]])
    model = codes.fit(features, seed)
    parts = codes.interiors(codes.encode(model, features).mean(0))
    if not parts:
        return {}
    probs = [membership(model, batch) for batch in images]
    shape = colors[0].shape[1:3]
    alerts = {}
    for region, code in parts:
        mask = (
            cv.resize(region.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )
        if not mask.any():
            continue
        net = fit(colors[0][:, mask], seed)
        coverage = []
        for batch, prob in zip(colors, probs, strict=True):
            weights = np.stack(
                [cv.resize(p[:, :, code], shape[::-1])[mask] for p in prob]
            )
            if not weighted:
                weights.fill(1)
            coverage.append(fractions(net, batch[:, mask], weights))
        train, val, test = coverage
        for i in np.flatnonzero((test < limits(train, val)).any(1)):
            alerts.setdefault(i, []).append((region, code))
    return {
        i: outline(probs[2][i], parts, images[2].shape[1:3])
        for i, parts in alerts.items()
    }


def review(images, *, weighted=True):
    colors = [np.stack([channels(im) for im in batch]) for batch in images]
    result = {}
    for j, seed in enumerate((42, 7)):
        result.update(
            {
                (i, j): mask
                for i, mask in inspect(images, colors, seed, weighted=weighted).items()
                if mask.any()
            }
        )
    return result
