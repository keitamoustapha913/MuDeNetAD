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


def neighborhood(region):
    return cv.dilate(region.astype("B"), np.ones((7, 7), "B"))


def outline(prob, parts, shape):
    mask = np.zeros(shape, bool)
    for region, code in parts:
        support = neighborhood(region)
        mask |= cv.resize(support * prob[:, :, code], shape[::-1]) > 0.5
    return mask


def shortages(net, colors, probs, code, mask, weighted):
    coverage = []
    for batch, prob in zip(colors, probs, strict=True):
        weights = np.stack(
            [cv.resize(p[:, :, code], mask.shape[::-1])[mask] for p in prob]
        )
        if not weighted:
            weights.fill(1)
        coverage.append(fractions(net, batch[:, mask], weights))
    train, val, test = coverage
    return test < limits(train, val)


def inspect(images, colors, seed, *, weighted=True, confirm=False):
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
        missing = shortages(net, colors, probs, code, mask, weighted)
        if confirm and missing.any():
            # A material can move outside its average region. Require the same
            # color group to be scarce across the support used for the outline.
            expanded = (
                cv.resize(
                    neighborhood(region), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            missing &= shortages(net, colors, probs, code, expanded, weighted)
        for i in np.flatnonzero(missing.any(1)):
            alerts.setdefault(i, []).append((region, code))
    return {
        i: outline(probs[2][i], parts, images[2].shape[1:3])
        for i, parts in alerts.items()
    }


def review(images, *, weighted=True, confirm=False):
    colors = [np.stack([channels(im) for im in batch]) for batch in images]
    result = {}
    for j, seed in enumerate((42, 7)):
        result.update(
            {
                (i, j): mask
                for i, mask in inspect(
                    images, colors, seed, weighted=weighted, confirm=confirm
                ).items()
                if mask.any()
            }
        )
    return result


def contrasts(train):
    total = train.sum(axis=(0, 3), dtype=np.int64)
    h, w = total.shape
    horizontal = total[:, : w // 2].sum() - total[:, w - w // 2 :].sum()
    vertical = total[: h // 2].sum() - total[h - h // 2 :].sum()
    # Each entry is the left-minus-right contrast after that many CCW turns.
    return np.array([horizontal, vertical, -horizontal, -vertical])


def orientation(train):
    """Choose the strongest bright-to-dark axis in the healthy mean image."""
    contrast = contrasts(train)
    winners = np.flatnonzero(contrast == contrast.max())
    return int(winners[0]) if len(winners) == 1 else None


def aligned_review(images, *, weighted=True, confirm=True):
    """Fix the sampling frame before either network sees its first patch."""
    turns = orientation(images[0])
    if turns is None:
        return {}
    if not turns:
        return review(images, weighted=weighted, confirm=confirm)
    aligned = [
        np.ascontiguousarray(np.rot90(batch, turns, axes=(1, 2))) for batch in images
    ]
    return {
        key: np.rot90(mask, -turns)
        for key, mask in review(aligned, weighted=weighted, confirm=confirm).items()
    }
