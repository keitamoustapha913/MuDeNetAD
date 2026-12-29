"""Predict a link's opposite attachment from one end of a recurring pair."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def features(image, row, palette, keep):
    a, b = row[:2]
    tilt = (b[6] - a[6]) / max(1, b[5] - a[5])
    result = []
    for region, sign in zip((a, b), (1, -1), strict=True):
        x, y, w, h = region[:4].astype(int)
        yy, xx = np.nonzero(palette[image[y : y + h, x : x + w]] > 0.7)
        if not yy.size or not np.ptp(yy):
            return np.full((2, 5), np.nan)
        slope = np.polyfit(yy, xx, 1)[0]
        ends = []
        for start in (0, 12):
            edge = round(region[5] + sign * (w / 2 + start))
            cols = edge + sign * np.arange(6)
            if cols.min() < 0 or cols.max() >= image.shape[1]:
                return np.full((2, 5), np.nan)
            points = np.nonzero(keep[image[:, cols]])[0]
            if not points.size:
                return np.full((2, 5), np.nan)
            ends.append(np.median(points) - region[6])
        near, far = ends
        result.append(
            [near, h, sign * slope, far - near - 12 * sign * tilt, sign * tilt]
        )
    return np.array(result)


def predict(train, observations, seed):
    """Share one predictor across both directions. Only training pairs set its scale."""
    x = torch.tensor(train, dtype=torch.float32)
    y = x.flip(1)[:, :, 0]
    scale = y.std().clamp_min(0.001)
    center = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.001)
    x = (x - center) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(400):
            loss = (net(x).squeeze(-1) - y / scale).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = torch.tensor(observations, dtype=torch.float32)
            return (net((z - center) / std).squeeze(-1) * scale).numpy()


def band(shape, row, offsets, radius):
    """Cover both possible repairs between the inner faces of the pair."""
    corners = []
    for r, sign in zip(row[:2], (1, -1), strict=True):
        x = r[5] + sign * r[2] / 2
        ends = [r[6] + min(offsets) - radius, r[6] + max(offsets) + radius]
        corners.extend((x, y) for y in ends[::sign])
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask.astype(bool)


def review(colors, rows, palette, keep, thickness):
    parts = [
        np.stack(
            [
                features(im, r, palette, keep)
                for im, r in zip(images, regions, strict=True)
            ]
        )
        for images, regions in zip(colors, rows, strict=True)
    ]
    train, val, test = parts
    ref = np.concatenate([train, val])
    if not np.isfinite(ref).all() or len(train) < 2:
        return {}
    # Reject unreliable attachments when a support or its nearby link is damaged.
    slope = np.quantile(abs(train[:, :, 2]), 0.99)
    drift = abs(ref[:, :, 3]).max()
    reliable = (
        np.isfinite(test).all((1, 2))
        & (abs(test[:, :, 2]) <= slope).all(1)
        & (abs(test[:, :, 3]) <= drift).all(1)
        & (abs(test[:, :, 0]) <= test[:, :, 1] / 2).all(1)
    )
    observations = np.concatenate(parts)
    changes = {}
    for column, seed in enumerate((42, 7), 2):
        expected = predict(train, observations, seed)
        error = abs(expected - observations[:, ::-1, 0]).mean(1)
        # Each endpoint is sampled on a discrete grid, with half a pixel of rounding.
        limit = error[: len(ref)].max() + 1
        for i in np.flatnonzero(reliable & (error[len(ref) :] > limit)):
            changes[i, column] = band(
                colors[2][i].shape, rows[2][i], test[i, :, 0], 2 * thickness
            )
    return changes
