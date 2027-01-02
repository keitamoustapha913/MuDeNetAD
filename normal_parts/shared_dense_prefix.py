"""Align parts by their shared initial appearance before predicting occupied length."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_spans import paint


def grid(angles, x, y):
    theta = np.deg2rad(angles)[:, None, None]
    return np.stack(
        [
            np.cos(theta) * x - np.sin(theta) * y[:, None],
            np.sin(theta) * x + np.cos(theta) * y[:, None],
        ],
        -1,
    ).astype("f")


def sample(im, coords, point):
    u = coords + np.array(point, dtype="f")
    return cv.remap(im, u.reshape(-1, u.shape[-2], 2), None, cv.INTER_LINEAR).reshape(
        u.shape[:-1]
    )


def align(im, point, coarse, ref):
    """Locate a common prefix without assuming which length follows it."""
    x = sample(im, coarse, point).astype("f")
    x -= x.mean((1, 2), keepdims=True)
    s = (x * ref[::2, ::2]).mean((1, 2)) / (x.std((1, 2)) + 1)
    a = s.argmax() * 4
    angles = a + np.arange(-6, 7)
    crops = sample(im, grid(angles, np.arange(-8, 72), np.arange(-23, 24)), point)
    scores = [
        cv.minMaxLoc(cv.matchTemplate(c, ref, cv.TM_CCOEFF_NORMED)) for c in crops
    ]
    j = np.argmax([u[1] for u in scores])
    _, score, _, (x, y) = scores[j]
    theta = angles[j]
    v = np.deg2rad(theta)
    xy = (
        point
        + np.array([np.cos(v), np.sin(v)]) * (x - 8)
        + np.array([-np.sin(v), np.cos(v)]) * (y - 7)
    )
    return score, theta, *xy


@torch.random.fork_rng(devices=[])
def occupancy(x, length, ends, seed, n=96, steps=250):
    """Rank the two healthy length estimates to provide supervision along each axis."""
    torch.manual_seed(seed)
    u = torch.tensor(x, dtype=torch.float).flatten(0, 1) / 128 - 1
    d = torch.arange(x.shape[-1])
    idx = torch.tensor(length[:n]).argsort(1).argsort(1)
    target = torch.tensor(ends)[idx].flatten()
    y = (d < target[:, None]).float()
    net = nn.Sequential(
        nn.Conv1d(37, 32, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(32, 16, 7, padding=6, dilation=2),
        nn.SiLU(),
        nn.Conv1d(16, 1, 7, padding=3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        ids = torch.randint(n * 2, (24,))
        z = u[ids]
        if j % 2:
            z = z.flip(1)
        loss = nn.functional.binary_cross_entropy_with_logits(net(z)[:, 0], y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(u).detach().sigmoid().numpy().reshape(len(x), 2, -1)


def reference(training, rows, angles):
    examples = []
    for path, pair, directions in zip(training, rows, angles, strict=True):
        image = read(path)
        for part, theta in zip(pair[:2], directions, strict=True):
            coords = grid(np.array([theta]), np.arange(64), np.arange(-16, 17))[0]
            patch = cv.remap(
                image, coords + part[3:5].astype("f") * 2, None, cv.INTER_LINEAR
            )
            examples.append(patch.mean(-1))
    return np.median(examples, axis=0).astype("B")


def fields(images, rows, ref):
    coarse = grid(np.arange(0, 360, 4), np.arange(0, 64, 2), np.arange(-16, 17, 2))
    poses = []
    strips = []
    for im, row in zip(images, rows, strict=True):
        pair = np.array([align(im, xy * 2, coarse, ref) for xy in row[:2, 3:5]])
        poses.append(pair)
        strips.append(
            np.stack(
                [
                    sample(
                        im,
                        grid(np.array([a]), np.arange(180), np.arange(-18, 19)),
                        [x, y],
                    )[0]
                    for _, a, x, y in pair
                ]
            )
        )
    return np.stack(poses), np.stack(strips)


def projection(shape, rows, pose, limits, radius):
    out = np.zeros(shape, bool)
    for row, (_, angle, x, y), span in zip(rows[:2], pose, limits, strict=True):
        if span is None:
            continue
        part = row.copy()
        part[3:6] = [x / 2, y / 2, angle]
        start, stop = np.array(span) / 2 + radius // 2
        out |= paint(shape, part, start, stop, round(radius * 0.85))
    return out


def whole(im, pose, end, profile):
    angles = pose[1] + np.arange(-14, 15)
    strip = sample(
        im, grid(angles, np.arange(16, end - 3), np.arange(-24, 25)), pose[2:]
    )
    target = np.tile(profile[:, None], (1, strip.shape[2]))
    scores = [
        cv.minMaxLoc(cv.matchTemplate(c, target, cv.TM_CCOEFF_NORMED)) for c in strip
    ]
    j = np.argmax([r[1] for r in scores])
    _, _, _, (_, y) = scores[j]
    out = pose.copy()
    out[1] = angles[j]
    v = np.deg2rad(angles[j])
    out[2:] += (y - 8) * np.array([-np.sin(v), np.cos(v)])
    return out


def compare(
    prior, rows, angles, original, poses, lengths, ends, radius, held, images, profile
):
    results = {
        name: list(prior) for name in ("raw", "quality", "redirect", "joint", "refined")
    }
    quality = poses[:, :, 0]
    cutoff = np.quantile(quality[:held], 0.25)
    short, long = ends
    middle = ends.mean()
    gap = long - short
    reliable = quality.min(1) >= cutoff
    good = rows[:, :2, 0].min(1) > 0
    early = (lengths.min(1) >= short / 2) & (lengths.min(1) < short - gap / 3)
    # Calibrate the weaker match within each pair separately for duplicate lengths.
    both = good & (quality.min(1) >= np.quantile(quality[:held].min(1), 0.25))
    combined = (lengths + original * 2) / 2
    repeated = np.zeros(len(rows), int)
    for sign in (-1, 1):
        allow = both.copy()
        if sign > 0:
            allow &= rows[:, :2, 2].max(1) < 0
        score = np.where(allow, ((combined - middle) * sign).min(1), -np.inf)
        repeated[score > max(gap / 8, score[:held].max())] = sign
    for j, old in enumerate(prior):
        i = held + j
        if not good[i]:
            continue
        if early[i]:
            k = lengths[i].argmin()
            target = short if lengths[i, 1 - k] > middle else long
            limits = [None, None]
            limits[k] = (lengths[i, k], target)
            mask = projection(old.shape, rows[i], poses[i], limits, radius)
            if not old.any():
                results["raw"][j] = mask
                if reliable[i]:
                    for name in ("quality", "redirect", "joint"):
                        results[name][j] = mask
            elif (
                reliable[i]
                and original[i].min() * 2 > middle
                and abs((angles[i, k] - poses[i, k, 1] + 180) % 360 - 180) > 90
            ):
                results["redirect"][j] = results["joint"][j] = mask
        elif repeated[i] and not old.any():
            limits = [ends, ends]
            results["joint"][j] = projection(
                old.shape, rows[i], poses[i], limits, radius
            )
        else:
            continue
        if results["joint"][j] is old:
            continue
        adjusted = poses[i].copy()
        for k, span in enumerate(limits):
            if span is not None:
                adjusted[k] = whole(
                    images[i], poses[i, k], min(long, lengths[i, k]), profile
                )
        results["refined"][j] = projection(old.shape, rows[i], adjusted, limits, radius)
    return results
