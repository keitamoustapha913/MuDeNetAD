"""Use the surviving extension of a broken component to orient its missing body."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_cell_reconstruction import profile
from .site_cell_surfaces import align, quantize


def train_review(train, table, typical, model, seed):
    body, ctx = model[1][0]
    if profile(body) is None or not np.any(ctx > 0.5):
        return None
    examples = [
        patch
        for im in train[::20]
        for patch, _ in align(
            im, table[quantize(im, 32)] > 0.5, typical, len(body) // 2
        )
    ]
    if len(examples) < 10:
        return None
    return fit(examples, model, seed)


@torch.random.fork_rng(devices=[])
def fit(data, model, seed, steps=240):
    body, ctx = model[1][0]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pos = ctx > 0.5
    neg = (ctx < -0.1) | (body > 0.6) | (np.indices(ctx.shape)[0] < len(ctx) // 5)
    x = torch.tensor(np.stack(data)[:, pos | neg].reshape(-1, 3)).float() / 128 - 1
    y = torch.tensor(np.tile(pos[pos | neg], len(data)), dtype=torch.float32)
    x = x - x.mean(1, keepdim=True)
    # Desaturate negative examples to discourage responses on gray dividers.
    x = torch.cat([x, x[y == 0] * 0.1])
    y = torch.cat([y, y[y == 0]])
    net = nn.Sequential(
        nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    pools = [np.where(y.numpy() == k)[0] for k in (0, 1)]
    for _ in range(steps):
        idx = np.concatenate([rng.choice(p, 256) for p in pools])
        z = net(x[idx])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(z, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evidence(net, view):
    x = torch.tensor(view).float() / 128 - 1
    return np.clip(
        (net(x - x.mean(-1, keepdim=True)).sigmoid().numpy()[..., 0] - 0.5) * 2, 0, 1
    )


def direction(net, im, center, minor, spacing):
    """Search radially and fit a line through the supported cross sections."""
    angles = np.deg2rad(np.arange(360))
    dirs = np.stack([np.cos(angles), np.sin(angles)], 1)
    start = max(1, round(0.14 * spacing))
    y, x = np.mgrid[-4:5, start:spacing]
    grid = (
        center
        + dirs[:, None, None] * x[..., None]
        + dirs[:, None, None, ::-1] * [1, -1] * y[..., None]
    )
    view = cv.remap(
        im, grid.reshape(-1, x.shape[1], 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(dirs), *x.shape, 3)
    strength = evidence(net, view)
    scores = (strength[:, 3:6].mean(1) - strength[:, [0, -1]].mean(1)).mean(1)
    k = scores.argmax()
    u = dirs[k]
    if scores[k] < 0.25 or abs(minor @ u) < 0.95:
        return None
    v = u[::-1] * [-1, 1]
    y, x = np.mgrid[-6:7, start:spacing]
    grid = center + u * x[..., None] + v * y[..., None]
    view = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)
    weights = evidence(net, view)
    counts = weights.sum(0)
    sel = (counts > 1) & (counts < 6)
    if sel.sum() < 6:
        return u
    offsets = (weights * y).sum(0)[sel] / counts[sel]
    slope = np.polyfit(x[0, sel], offsets, 1)[0]
    axis = u + v * slope
    return axis / np.linalg.norm(axis)


def complete(net, im, mask, labels, idx, center, model):
    body = model[1][0][0]
    peaks, _, spacing = profile(body)
    xy = np.column_stack(np.where(labels == idx)[::-1])
    if len(xy) < 3:
        return None
    minor = np.linalg.eigh(np.cov(xy.T))[1][:, 0]
    axis = direction(net, im, center, minor, spacing)
    if axis is None:
        return None
    # The centroid of the fragment lies inward from the peak of an intact end.
    inset = round(spacing * 0.06) * (2 if len(xy) < body.sum() / 2 else 1)
    rotation = np.stack([axis, axis[::-1] * [-1, 1]], 1)
    transform = np.column_stack(
        [rotation, center - rotation @ [peaks[1] - inset, len(body) // 2]]
    )
    projected = cv.warpAffine(body, transform, mask.shape[::-1])
    kernel = np.ones((3, 3), "B")
    out = cv.morphologyEx(
        np.uint8((projected > 0.3) & (mask == 0)), cv.MORPH_OPEN, kernel
    )
    return cv.dilate(out, kernel) > 0 if out.any() else None
