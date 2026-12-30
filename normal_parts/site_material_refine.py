"""Refine connected material by learning expected chroma from healthy texture."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_normals, read

POLICIES = ("raw_span_depth", "unconditional_color", "conditional_color")


def features(im):
    b, g, r = cv.split(im.astype("f"))
    l = (b + g + r) / 3
    z = np.dstack(
        (
            l,
            abs(l - cv.blur(l, (3, 3))),
            abs(l - cv.blur(l, (11, 11))),
            r - b,
            2 * g - r - b,
        )
    )
    avg = cv.blur(z, (9, 9))
    std = np.sqrt(np.maximum(0, cv.blur(z * z, (9, 9)) - avg * avg))
    return np.dstack((avg[:, :, :3], std, avg[:, :, 3:]))[::2, ::2]


@torch.random.fork_rng(devices=[])
def fit(ims, roi, seed):
    if not roi.any():
        return None
    rng = np.random.default_rng(seed)
    bank0 = np.vstack(
        [features(im)[roi][rng.integers(roi.sum(), size=512)] for im in ims]
    )
    t = torch.from_numpy(bank0)
    mu = t.mean(0)
    std = t.std(0).clip(min=1e-5)
    norm = (t - mu) / std
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 4)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(1200):
        a = norm[torch.randint(len(t), (512,))]
        mean, scale = net(a[:, :8]).chunk(2, dim=-1)
        scale = F.softplus(scale) + 0.05
        loss = ((a[:, 8:] - mean).abs() / scale + scale.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, std


@torch.no_grad()
def scores(im, model):
    net, mu, std = model
    t = (torch.from_numpy(features(im)) - mu) / std
    mean, scale = net(t[:, :, :8]).chunk(2, dim=-1)
    score = ((t[:, :, 8:] - mean).abs() / (F.softplus(scale) + 0.05)).mean(-1).numpy()
    raw = t[:, :, 8:].abs().mean(-1).numpy()
    return tuple(cv.resize(z, im.shape[1::-1]) for z in (raw, score))


def trace(score, mask, unit):
    # Require more evidence as we move away from the original support.
    z = cv.blur(score, (5, 5))
    level = np.median(z[mask])
    if not level > 0:
        return None
    radius = max(1, round(unit / 4))
    outer = cv.distanceTransform((~mask).astype("B"), cv.DIST_L2, 5)
    inner = cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5)
    penalty = np.exp((np.minimum(outer, radius) - inner) / (2 * radius))
    active = (z > level * 0.8 * penalty) & (outer <= radius)
    size = 2 * round(unit / 6) + 1
    out = cv.morphologyEx(
        active.astype("B"), cv.MORPH_CLOSE, np.ones((size, size), "B")
    )
    return out.astype(bool) if out.any() else None


def capture(proposals, materials):
    """Keep only newly expanded material, excluding corrections shared by both policies."""
    for i, options in enumerate(proposals):
        earlier, final = options[-2:]
        if (
            final is not None
            and final.any()
            and (earlier is None or final.sum() != earlier.sum())
        ):
            materials[i] = final
        yield options


def inspect(root, paths, areas, materials, reviewer, seed):
    candidates = {i: m for i, m in materials.items() if m.sum() == areas[i]}
    if not candidates:
        return
    model = fit(load_normals(root / "train/good"), reviewer.roi, seed)
    if model is None:
        return
    for i, path in enumerate(paths):
        if i not in candidates:
            yield None, None
            continue
        yield tuple(
            trace(z, candidates[i], reviewer.unit) for z in scores(read(path), model)
        )
