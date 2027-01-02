"""Learn missing sectors by interrupting intact radial profiles."""

import numpy as np
import torch
from torch import nn

from .shared_arcs import ANGLES, project, smooth


def bounds(samples):
    radius = np.median(samples, axis=(0, 1, 3))
    mid = (radius.max() + radius.min()) / 2
    indices = np.flatnonzero(radius > mid)
    if not len(indices) or indices[0] < 2 or indices[-1] >= len(radius) - 1:
        return None
    return int(indices[0]), int(indices[-1])


def corrupt(x, inner):
    n, _, angles = x.shape
    center = torch.randint(angles, (n, 1))
    span = torch.randint(2, angles // 3, (n, 1))
    delta = (torch.arange(angles) - center + angles // 2) % angles - angles // 2
    mask = delta.abs() < span
    mask[: n // 4] = False
    base = x[:, : inner // 2].mean(1, keepdim=True)
    noise = torch.randn_like(x) * 0.015
    alpha = torch.rand(n, 1, 1) * 0.25
    altered = base + (x - base) * alpha + noise
    return torch.where(mask[:, None], altered, x), mask.float()


@torch.random.fork_rng(devices=[])
def fit(fields, inner, seed, steps=250):
    torch.manual_seed(seed)
    size = fields.shape[-2]
    x = torch.tensor(fields.reshape(-1, size, ANGLES)).float() / 255
    net = nn.Sequential(
        nn.Conv1d(size, 24, 1),
        nn.SiLU(),
        nn.Conv1d(24, 16, 5, padding=2, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(16, 1, 3, padding=1, padding_mode="circular"),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        patch, target = corrupt(x[torch.randint(len(x), (32,))], inner)
        out = net(patch)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(out, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def predict(net, fields):
    size = fields.shape[-2]
    x = torch.tensor(fields.reshape(-1, size, ANGLES)).float() / 255
    return (
        torch.cat([net(batch) for batch in x.split(64)])
        .reshape(*fields.shape[:2], ANGLES)
        .numpy()
    )


def compare(fields, confidence, centers, nt, held, prior, seed, margin):
    radii = bounds(fields[:nt])
    if radii is None:
        raise ValueError("No interior bright band")
    inner, outer = radii
    net = fit(fields[:nt], inner, seed)
    logits = predict(net, fields)
    peak = smooth(logits, 1).max(-1)
    opening = fields[:, :, : fields.shape[-2] // 4]
    plug = opening.mean((-2, -1)) + opening.std((-2, -1))
    limit = peak[:held].max()
    ceiling = plug[:held].max()
    typical = np.median(confidence[:held])
    outputs = {name: list(prior) for name in ("sector", "opening", "joint")}
    band = (max(2, inner - margin), outer + margin)
    for index, old in enumerate(prior):
        i = held + index
        j = peak[i].argmax()
        # Reject empty locations and confident intact parts under shadows.
        if peak[i, j] > limit and 0 < confidence[i, j] < typical:
            mask = project(old.shape, centers[i, j], band, logits[i, j] > 0)
            outputs["sector"][index] = outputs["joint"][index] = mask
        j = plug[i].argmax()
        if plug[i, j] > ceiling:
            mask = project(old.shape, centers[i, j], band)
            outputs["opening"][index] = outputs["joint"][index] = mask
    return outputs
