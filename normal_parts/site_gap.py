"""Learn foreground continuity even when the observed span is disconnected."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import discover, ends, span


def crop(im, cut, axis):
    im = im.swapaxes(0, 1).copy() if axis else im
    boxes = ends(im, cut)
    if len(boxes) != 2:
        return None
    (x, y, w, h), (u, v, _, d) = boxes
    if u <= x + w:
        return None
    return im[:, x + w : u], x + w, (y, v), (h, d)


def learn(train, seed):
    found = discover(train, seed)
    if found is None:
        return None
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        data = crop(im, *found)
        if data is None:
            continue
        patch = data[0]
        mask = span(patch, 0, patch.shape[1], found[0])
        if mask.any(0).mean() < 0.9 or mask.all():
            continue
        samples.append([rng.choice(patch[m], 128) for m in (~mask, mask)])
    if len(samples) < 0.8 * len(train):
        return None
    x = torch.tensor(np.stack(samples), dtype=torch.float32).reshape(-1, 3) / 127.5 - 1
    y = torch.arange(2).repeat_interleave(128).repeat(len(samples))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 2)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.015)
        for _ in range(400):
            i = torch.randint(len(x), (512,))
            loss = nn.functional.cross_entropy(net(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return found, net.eval()


def missing(fg, starts, heights):
    occupied = fg.any(0)
    y, x = np.ogrid[: fg.shape[0], : fg.shape[1]]
    if not occupied.any():
        t = np.linspace(0, 1, fg.shape[1])
        top = np.interp(t, [0, 1], starts)
        bottom = top + np.interp(t, [0, 1], heights)
        return 1.0, (y >= top) & (y < bottom)
    valid = np.flatnonzero(occupied)
    bounds = np.flatnonzero(np.diff(np.r_[False, ~occupied, False]))
    if not len(bounds):
        return 0.0, np.zeros_like(fg)
    i = np.argmax(bounds[1::2] - bounds[::2])
    a, b = bounds[2 * i : 2 * i + 2]
    mass = fg.sum(0)
    width = np.median(mass[valid])
    center = np.interp(x, valid, (fg * y).sum(0)[valid] / mass[valid])
    mask = (x >= a) & (x < b) & (np.abs(y - center) <= width)
    return (b - a) / len(occupied), mask


def continuity(fg, starts, heights):
    value, mask = missing(fg, starts, heights)
    if not fg.any():
        return value, mask
    mass = fg.sum(0)
    width = np.median(mass[mass > 0])
    length = fg.shape[1]
    if mask.any():
        cols = np.flatnonzero(mask.any(0))
        if min(cols[0], length - 1 - cols[-1]) < width:
            value = max(0.0, value - width / length)
    _, labels, stats, _ = cv.connectedComponentsWithStats(fg.astype("uint8"))
    parts = sorted(
        (int(x), int(x + w), i)
        for i, (x, _, w, _, _) in enumerate(stats[1:], 1)
        if w > length / 4
    )
    if len(parts) != 2:
        return value, mask
    (a, b, i), (c, d, j) = parts
    if b < c or a > width or length - d > width or d <= b:
        return value, mask
    y, x = np.ogrid[: fg.shape[0], :length]
    lo = np.median(np.flatnonzero(labels[:, b - 1] == i))
    hi = np.median(np.flatnonzero(labels[:, c] == j))
    overlap = (x >= c - width / 2) & (x <= b + width / 2)
    region = overlap & (y >= min(lo, hi) - width / 2) & (y <= max(lo, hi) + width / 2)
    return (b - c + width) / length, region


@torch.no_grad()
def score(model, im, control=False, simple=False):
    found, net = model
    data = crop(im, *found)
    out = np.zeros(im.shape[:2], bool)
    if data is None:
        return 0.0, out
    patch, left, starts, heights = data
    if control:
        from .constellation import chroma

        fg = chroma(patch) > found[0] / 2
    else:
        logits = net(torch.tensor(patch, dtype=torch.float32) / 127.5 - 1)
        fg = (logits[..., 1] > logits[..., 0]).numpy()
    fg = cv.morphologyEx(
        fg.astype("uint8"), cv.MORPH_OPEN, np.ones((3, 3), "uint8")
    ).astype(bool)
    value, mask = (missing if simple else continuity)(fg, starts, heights)
    oriented = out.T if found[1] else out
    oriented[:, left : left + mask.shape[1]] = mask
    return value, out


def inspect(train, validation, photos, prior, seed):
    """Fill blank masks only. No test annotations or product identifiers required."""
    model = learn(train, seed)
    if model is None:
        return list(prior)
    limit = max(score(model, im)[0] for im in validation)
    result = []
    for im, old in zip(photos, prior, strict=True):
        if old.any():
            result.append(old)
            continue
        value, mask = score(model, im)
        result.append(mask if value > limit else old)
    return result
