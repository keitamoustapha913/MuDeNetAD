"""Learn local continuity by cutting and rejoining healthy links."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def strip(image, row, keep, grid_width):
    """Use the learned palette at original resolution between the inner faces."""
    a, b = row[:2]
    scale = image.shape[1] / grid_width
    lo = round((a[5] + a[2] / 2 + 1) * scale)
    hi = round((b[5] - b[2] / 2) * scale)
    if lo < 0 or hi > image.shape[1] or hi <= lo:
        return 0, np.zeros((image.shape[0], 0), bool)
    blue, green, red = (image[:, lo:hi].astype("i") // 32).transpose(2, 0, 1)
    mask = keep[blue * 64 + green * 8 + red]
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    include = stats[:, 4] >= mask.shape[1]
    include[0] = False
    return lo, include[labels]


def profile(m):
    count = m.sum(0)
    center = (np.arange(m.shape[0]) @ m) / np.maximum(count, 1)
    grad = np.roll(center, -1) - np.roll(center, 2)
    grad[:2] = 0
    grad[-1:] = 0
    grad[~((count > 0) & (np.roll(count, 2) > 0) & (np.roll(count, -1) > 0))] = 0
    return np.stack((count, abs(grad)), 0).astype("f")


def synthetic(masks, seed, n=2000):
    rng = np.random.default_rng(seed)
    x = []
    y = []
    for _ in range(n):
        m = masks[rng.integers(len(masks))]
        start = rng.integers(m.shape[1] - 96)
        piece = m[:, start : start + 96]
        left = rng.integers(16, 60)
        right = left + rng.integers(3, 36)
        target = np.zeros(96, "f")
        if rng.random() < 0.8:
            target[left:right] = 1
            shift = rng.choice([-1, 1]) * rng.integers(3, 16)
            s = np.roll(piece, shift, 0)
            if shift > 0:
                s[:shift] = False
            else:
                s[shift:] = False
            mode = rng.random()
            if mode < 0.25:
                target[:] = 0
                target[left - 3 : left + 4] = 1
                piece = np.column_stack([piece[:, :left], s[:, left:]])
            elif mode < 0.625:
                piece = np.column_stack(
                    [piece[:, :left], np.zeros_like(piece[:, left:right]), s[:, right:]]
                )
            else:
                piece = np.column_stack(
                    [piece[:, :right], np.zeros_like(piece[:, right:])]
                ) | np.column_stack([np.zeros_like(s[:, :left]), s[:, left:]])
        x.append(profile(piece))
        y.append(target)
    return torch.tensor(np.stack(x)) / 10, torch.tensor(np.stack(y))


def fit(masks, seed):
    with torch.random.fork_rng(devices=[]):
        return _fit(masks, seed)


def _fit(masks, seed):
    x, y = synthetic(masks, seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(2, 16, 5, padding=2, padding_mode="replicate"),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, padding=2, padding_mode="replicate"),
        nn.SiLU(),
        nn.Conv1d(16, 1, 5, padding=2, padding_mode="replicate"),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        ix = torch.randint(len(x), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ix])[:, 0], y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def outline(m, score, limit, thickness):
    mask = np.zeros_like(m)
    hits = np.flatnonzero(score > limit)
    for seq in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1):
        if len(seq) < 3:
            continue
        x0, x1 = seq[0], seq[-1] + 1
        sides = [
            np.nonzero(m[:, max(0, x0 - 5) : x0])[0],
            np.nonzero(m[:, x1 : x1 + 5])[0],
        ]
        pos = [np.median(t) for t in sides if t.size]
        if not pos:
            continue
        start, stop = max(0, x0 - 2), min(m.shape[1], x1 + 2)
        radius = thickness * 0.6
        if not m[:, x0:x1].any(0).all():
            # Interpolate across missing material instead of filling the bounding box.
            centers = np.linspace(pos[0], pos[-1], stop - start)
            mask[:, start:stop] |= (
                abs(np.arange(m.shape[0])[:, None] - centers) <= radius
            )
        else:
            top, bottom = min(pos) - radius, max(pos) + radius
            mask[max(0, round(top)) : round(bottom) + 1, start:stop] = True
    return mask


def review(images, rows, axis, keep, grid_width):
    parts = [
        [
            strip(im.transpose(1, 0, 2) if axis else im, r, keep, grid_width)
            for im, r in zip(batch, regions, strict=True)
        ]
        for batch, regions in zip(images, rows, strict=True)
    ]
    train = [m for _, m in parts[0] if m.shape[1] > 96]
    reference = [m for group in parts[:2] for _, m in group]
    if not train or any(m.shape[1] < 3 or not m.any() for m in reference):
        return {}
    thickness = np.median(np.concatenate([m.sum(0) for m in train]))
    if thickness <= 0:
        return {}
    changes = {}
    for column, seed in enumerate((42, 7), 2):
        model = fit(train, seed)

        def score(m, model=model):
            with torch.no_grad():
                return model(torch.tensor(profile(m))[None] / 10)[0, 0].numpy()

        limit = max(score(m).max() for m in reference)
        for i, (lo, m) in enumerate(parts[2]):
            if m.shape[1] < 3:
                continue
            region = outline(m, score(m), limit, thickness)
            if region.any():
                out = np.zeros(images[2].shape[1:3], bool)
                oriented = out.T if axis else out
                oriented[:, lo : lo + m.shape[1]] = region
                changes[i, column] = out
    return changes
