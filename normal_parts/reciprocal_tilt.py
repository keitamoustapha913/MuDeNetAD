"""Estimate local attachment offsets using agreement between healthy ends."""

from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .constellation import chroma


def support_mask(image, cut, width):
    side = image[:, : image.shape[1] // 2]
    size = 2 * round(0.75 * width) + 1
    return cv.morphologyEx(
        np.uint8(chroma(side) > cut), cv.MORPH_OPEN, np.ones((size, size), "uint8")
    )


def measure(image, direction, cut, width):
    """Return contact, attachment row, body center and local pose features."""
    side = image[:, : image.shape[1] // 2]
    mask = support_mask(image, cut, width)
    rows, x = np.where(mask)
    if not len(rows):
        return None
    r = np.unique(rows)
    edge = mask.shape[1] - 1 - mask[r, ::-1].argmax(1)
    inside = abs(r - r.mean()) < np.ptp(r) * 0.4
    if inside.sum() < 2:
        return None
    slope = np.polyfit(r[inside], edge[inside], 1)[0]
    start = int(edge.max()) + round(width / 3)
    patch = side[:, start : start + round(width * 2)].astype("f")
    if not patch.size:
        return None
    patch -= patch.mean(2, keepdims=True)
    evidence = np.maximum(patch @ direction - cut * 0.3, 0) ** 2
    if not evidence.any():
        return None
    y = np.searchsorted(evidence.sum(1).cumsum(), evidence.sum() / 2)
    return [
        start,
        y,
        rows.mean(),
        slope * 10,
        np.ptp(r) / (width * 10),
        (start - x.mean()) / (width * 3),
    ]


def offsets(features, n, seed, shuffle=False):
    """Learn a shared pose correction without access to the measured attachment as input."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(features[:, :, 3:], dtype=torch.float32)
        d = torch.tensor(features[:, :, 1] - features[:, :, 2], dtype=torch.float32)
        net = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(160):
            residual = d[:n] - net(x[:n]).squeeze(2)
            loss = (residual[:, 0] - residual[:, 1].roll(int(shuffle))).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (d - net(x).squeeze(2)).numpy()


def outline(features, offset, margin, shape):
    h, w = shape
    left, right = features[:, 0]
    if left + right >= w - 1:
        return None
    x = np.arange(w)
    t = ((x - left) / (w - 1 - left - right)).clip(0, 1)
    base = features[:, 1] - offset
    line = base[0] * (1 - t) + base[1] * t
    y = np.arange(h)[:, None] - line
    return (
        (x >= left)
        & (x < w - right)
        & (y >= offset.min() - margin)
        & (y < offset.max() + margin)
    )


def supported(features, healthy, width):
    tilt = abs(features[:, :, 3])
    reach = abs(features[:, :, 1] - features[:, :, 2]) / (
        features[:, :, 4] * width * 10
    ).clip(1)
    return (tilt <= tilt[healthy].max()).all(1) & (reach <= reach[healthy].max()).all(1)


def color_cut(train):
    sample = train[:: max(1, len(train) // 48)]
    return cv.threshold(
        np.vstack([chroma(im)[::6, ::6] for im in sample]), 0, 1, cv.THRESH_OTSU
    )[0]


def observations(train, val, test, axis, colors, width):
    cut = color_cut(train)
    frames = np.full((len(colors), 2, 6), np.nan)
    for i, raw in enumerate(chain(train, val, test)):
        im = raw.swapaxes(0, 1) if axis else raw
        for j, view in enumerate((im, im[:, ::-1])):
            row = measure(view, colors[i], cut, width)
            if row is not None:
                frames[i, j] = row
    return frames


def compare(train, val, test, axis, frames, width, eligible, seed):
    n, k = len(train), len(train) + len(val)
    use = np.isfinite(frames).all((1, 2))
    use[k:] &= eligible
    indices = np.flatnonzero(use)
    count = int((indices < n).sum())
    if count < 8 or not (indices >= k).any():
        return {}
    features = frames[indices]
    raw = features[:, :, 1] - features[:, :, 2]
    x = features[:, :, 3:]
    coeff = np.linalg.lstsq(
        x[:count, 0] - x[:count, 1], raw[:count, 0] - raw[:count, 1], rcond=None
    )[0]
    # A missing edge or an unattached span can invalidate the pose estimate.
    reliable = supported(features, indices < k, width)
    results = {}
    for name, position in [
        ("uncorrected", raw),
        ("linear", raw - x @ coeff),
        ("shuffled", offsets(features, count, seed, True)),
        ("neural", offsets(features, count, seed)),
    ]:
        error = abs(position[:, 0] - position[:, 1])
        limit = error[indices < k].max()
        changes = {}
        for j in np.flatnonzero((indices >= k) & reliable & (error > limit)):
            i = indices[j] - k
            shape = test[i].shape[:2]
            mask = outline(
                features[j],
                position[j],
                limit + width / 2,
                shape[::-1] if axis else shape,
            )
            if mask is not None:
                changes[i] = mask.T if axis else mask
        results[name] = changes
    return results
