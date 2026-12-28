"""Estimate the size of paired parts from the appearance between them."""

import numpy as np
import torch
from torch import nn


def appearance(grid, gap, cut):
    # Stay away from the adjacent parts when measuring the connecting material.
    x = np.arange(grid.shape[2])
    width = gap[:, 0].sum(1)
    center = gap[:, 0].argmax(1) + (width - 1) / 2
    inside = abs(x - center[:, None]) < width[:, None] / 4
    b = grid.astype("f")
    strength = b.max(3) - b.min(3)
    weight = (gap & inside[:, None]) * np.maximum(strength - cut / 2, 0) ** 2
    vec = ((b - b.mean(3, keepdims=True)) * weight[:, :, :, None]).sum((1, 2))
    return vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(1)


def predict(colors, targets, seed, steps=160):
    """Fit on the supplied healthy targets only. Both ends share a prediction."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(colors, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        mean = y.mean((0, 1))
        scale = y.std((0, 1)).clamp_min(1)
        net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 3))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            loss = (net(x[: len(y)])[:, None] - (y - mean) / scale).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (net(x) * scale + mean).numpy()


def outline(features, expected, gap, chroma, cut):
    """Mark alternative changes at the two edges while preserving the attachment."""
    h, w = gap.shape
    cols = np.flatnonzero(gap[0])
    if not len(cols):
        return None
    y, x = np.indices((h, w))
    centers = features[:, 1].copy()
    centers[1] = w - 1 - centers[1]
    result = gap & (chroma > cut / 2)
    reach = max(1, round(float(features[:, 3].mean()) ** 0.5))
    anchors = []
    for region in [cols[:reach], cols[-reach:]]:
        weight = np.maximum(chroma[:, region].astype("f") - cut / 2, 0) ** 2
        if not weight.any():
            return None
        anchors.append((weight * np.arange(h)[:, None]).sum() / weight.sum())
    error = features[:, 4] - expected
    ref = abs(error).argmax()
    change = abs(error[ref])
    size = features[ref, 4]
    a = features[ref, 2] - size / 2
    b = a + size
    if error[ref] < 0:
        bands = [(a - change, a), (b, b + change)]
    else:
        bands = [
            (a, min(a + change, anchors[ref] - 1)),
            (max(b - change, anchors[ref] + 1), b),
        ]
    for j in range(2):
        inside = abs(x - centers[j]) < features[j, 3] / 2
        for lo, hi in bands:
            shift = anchors[j] - anchors[ref]
            result |= inside & (y >= lo + shift) & (y < hi + shift)
    return result


def compare(grid, gap, color, cut, feat, n, k, eligible, prior, seed):
    colors = appearance(grid, gap, cut)
    targets = feat[:n, :, [0, 3, 4]]
    design = np.column_stack([colors, np.ones(len(colors))])
    coef = np.linalg.lstsq(design[:n], targets.mean(1), rcond=1e-5)[0]
    for name, pred in [
        ("linear", design @ coef),
        ("shuffled", predict(colors, np.roll(targets, 1, axis=0), seed)),
        ("neural", predict(colors, targets, seed)),
    ]:
        error = abs(pred[:, None, 2] - feat[:, :, 4]).max(1)
        limit = error[:k].max()
        out = prior.copy()
        for i in np.flatnonzero(eligible & (error[k:] > limit)):
            j = k + i
            patch = outline(feat[j], pred[j, 2], gap[j], color[j], cut)
            if patch is not None:
                out[i] = patch
        yield name, out
