"""Predict one attachment's relative height from the other on paired regions."""

import numpy as np
import torch
from torch import nn

from .site_span_votes import gap, measure_link

POLICIES = (
    "textures",
    "direct",
    "neural",
    "confident",
    "direct_first",
    "neural_first",
    "confident_first",
)


def measure(images, ref, n):
    ax, _, fg, projection, sizes, left, right = measure_link(images, ref, n)
    color = np.ptp(images, axis=3)
    if ax:
        color = color.transpose(0, 2, 1)
    rows = []
    y = np.arange(fg.shape[1])[:, None]
    for mask, profile, size, contrast in zip(fg, projection, sizes, color, strict=True):
        pair = []
        for i, (lo, hi) in enumerate(((0, left), (right, fg.shape[2]))):
            ids = np.flatnonzero(profile[lo:hi] >= 0.65 * size[i]) + lo
            if not len(ids) or not size[i]:
                pair.append([0] * 5)
                continue
            center = np.where(mask[:, ids])[0].mean()
            edge = ids[0] if i else ids[-1]
            columns = edge + (-1 if i else 1) * np.arange(2, 7)
            patch = contrast[:, columns]
            response = np.where(abs(y - center) < 0.6 * size[i], patch, 0)
            peak = np.median(response.argmax(0))
            pair.append(
                [peak - center, peak, edge, len(ids), np.median(response.max(0))]
            )
        rows.append(pair)
    return ax, sizes, np.asarray(rows)


@torch.random.fork_rng(devices=[])
def errors(offsets, n, seed):
    """Regress the second offset, using the training partition for scaling."""
    torch.manual_seed(seed)
    x = torch.tensor(offsets, dtype=torch.float32)
    center = x[:n].mean(0)
    scale = x[:n].std(0).clamp_min(1)
    z = (x - center) / scale
    net = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(300):
        loss = nn.functional.smooth_l1_loss(net(z[:n, :1]), z[:n, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return ((net(z[:, :1])[:, 0] - z[:, 1]) * scale[1]).numpy()


def outside(values, h):
    return (values[h:] < values[:h].min()) | (values[h:] > values[:h].max())


def compare(images, ref, n, m, seed):
    h = n + m
    masks = np.zeros((len(images) - h, 3, *images.shape[1:3]), bool)
    bounds = gap(ref)
    if (
        bounds is None
        or bounds[1] <= 0
        or bounds[2] >= images.shape[2 - bounds[0]]
        or bounds[2] - bounds[1] < 12
    ):
        return masks
    ax, sizes, rows = measure(images, ref, n)
    if sizes[:h].min() == 0:
        return masks
    offsets = rows[:, :, 0]
    error = errors(offsets, n, seed)
    validation = offsets[n:h, 1]
    if np.mean(abs(error[n:h])) >= 0.5 * np.mean(
        abs(validation - np.median(offsets[:n, 1]))
    ):
        return masks
    good = ~outside(sizes[:, 0] - sizes[:, 1], h)
    good &= (sizes[h:].min(1) >= sizes[:h].min()) & (
        sizes[h:].max(1) <= sizes[:h].max()
    )
    direct = outside(offsets[:, 0] - offsets[:, 1], h)
    learned = outside(error, h)
    strong = rows[h:, :, 4].min(1) >= rows[:h, :, 4].min()
    triggers = np.stack([direct, learned, learned & strong], 1) & good[:, None]
    view = masks.transpose(0, 1, 3, 2) if ax else masks
    pad = round(np.median(rows[:n, :, 3]))
    for i in np.flatnonzero(triggers.any(1)):
        lo, hi = sorted(rows[h + i, :, 1].astype(int))
        left, right = rows[h + i, :, 2].astype(int)
        view[i, triggers[i], max(0, lo - pad) : hi + pad + 1, left + 1 : right] = True
    return masks
