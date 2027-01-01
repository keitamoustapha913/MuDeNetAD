"""Estimate pose within each discovered cell and compare aligned healthy peers."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.grid_instances import lattice, sections


def discover(images):
    xy = lattice(images.mean(0), 15, 20)
    if xy is None or any(
        a[0] < 8 or a[-1] >= length - 8 or np.diff(a).min() < 30
        for a, length in zip(xy, images.shape[1:3][::-1], strict=True)
    ):
        return None
    contrast = np.ptp(images[::8], axis=-1).reshape(-1, 1)
    cutoff = cv.threshold(contrast, 0, 1, cv.THRESH_OTSU)[0]
    return xy, cutoff


def pose(crop, cutoff, rotate=True, isolate=False):
    foreground = np.ptp(crop, axis=2) > cutoff
    if isolate and foreground.any():
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            foreground.astype("uint8")
        )
        foreground = labels == (1 + stats[1:, cv.CC_STAT_AREA].argmax())
    points = np.argwhere(foreground)[:, ::-1].astype("f")
    if len(points) < 3:
        return None
    center = points.mean(0)
    axis = cv.PCACompute(points, mean=None)[1][0]
    angle = float(np.degrees(np.arctan2(axis[1], axis[0]))) if rotate else 0
    matrix = cv.getRotationMatrix2D(tuple(center), angle, 1)
    matrix[:, 2] += 28 - center
    tile = cv.warpAffine(crop, matrix, (57, 57), borderValue=(30, 30, 30))
    if rotate and tile[27:30, 40:54].mean() < tile[27:30, 3:17].mean():
        matrix[0] *= -1
        matrix[0, 2] += 56
        tile = tile[:, ::-1]
    return tile, matrix


def collect(images, layout, rotate=True, isolate=False):
    xy, cutoff = layout
    tiles = []
    positions = []
    for i, im in enumerate(images):
        for cell in sections(im, xy)[0]:
            l, t, r, b = cell
            result = pose(im[t:b, l:r], cutoff, rotate, isolate)
            if result is not None:
                tile, matrix = result
                tiles.append(tile)
                positions.append((i, cell, matrix))
    if not tiles:
        return np.empty((0, 57, 57, images.shape[-1]), dtype=images.dtype), positions
    return np.stack(tiles), positions


def restore(shape, cell, matrix, mask):
    l, t, r, b = cell
    canvas = np.zeros(shape, np.uint8)
    canvas[t:b, l:r] = cv.warpAffine(
        mask.astype("uint8"),
        matrix,
        (r - l, b - t),
        flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST,
    )
    return canvas > 0


def values(tiles):
    x = torch.from_numpy(tiles).float()
    return torch.stack([x.mean(-1), x.amax(-1) - x.amin(-1)], -1)


def reference(tiles):
    x = values(tiles)
    return x.mean(0), x.std(0).clamp_min(5)


def features(x, mean, std):
    z = (x - mean) / std
    return torch.cat(
        [x / 128 - 1, mean.expand_as(x) / 128 - 1, std.expand_as(x) / 32, z], -1
    )


@torch.random.fork_rng(devices=[])
def learn(tiles, ref, seed, steps=500):
    torch.manual_seed(seed)
    mean, std = ref
    bank = values(tiles)
    model = nn.Sequential(
        nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        n = 1024
        a = torch.randint(len(bank), (n,))
        y, x = torch.randint(57, (2, n))
        real = bank[a, y, x]
        expected = mean[y, x]
        spread = std[y, x]
        donor = bank[a, torch.randint(57, (n,)), torch.randint(57, (n,))]
        corrupt = torch.where(
            torch.rand(n, 1) < 0.5,
            donor,
            (real + torch.randn_like(real) * 50).clamp(0, 255),
        )
        target = ((corrupt - real).abs().amax(1) > 25).float()
        logits = model(
            torch.cat([features(v, expected, spread) for v in (real, corrupt)])
        ).flatten()
        loss = F.binary_cross_entropy_with_logits(
            logits, torch.cat([torch.zeros_like(target), target])
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def fields(tiles, ref, model):
    for start in range(0, len(tiles), 64):
        x = values(tiles[start : start + 64])
        if model is None:
            field = ((x - ref[0]) / ref[1]).abs().amax(-1)
        else:
            field = model(features(x, *ref)).squeeze(-1)
        for f in field.numpy():
            yield cv.blur(f, (3, 3))


def vacancies(images, layout, positions):
    xy, _ = layout
    present = {(i, cell) for i, cell, _ in positions}
    masks = {}
    for i, im in enumerate(images):
        for cell in sections(im, xy)[0]:
            if (i, cell) in present:
                continue
            if i not in masks:
                masks[i] = np.zeros(im.shape[:2], bool)
            l, t, r, b = cell
            masks[i][t:b, l:r] = True
    return masks
