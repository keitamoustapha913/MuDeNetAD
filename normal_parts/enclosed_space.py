"""Learn recurring empty spaces from normal examples to refine filled warnings."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .opening_scan import discover


def features(gray, mask, offset):
    x, y = offset
    h, w = mask.shape
    inside = gray[y : y + h, x : x + w][mask > 0].astype("f")
    patch = cv.getRectSubPix(
        gray, (2 * w, 2 * h), (float(x + (w - 1) / 2), float(y + (h - 1) / 2))
    )
    scale = max(float(np.percentile(patch, 90) - np.percentile(patch, 10)), 1.0)
    depth = cv.distanceTransform(np.pad(mask, 1), cv.DIST_L2, 5).max()
    return [
        inside.size / (h * w),
        min(h, w) / max(h, w),
        depth / np.sqrt(inside.size),
        inside.std() / scale,
        (np.median(patch) - inside.mean()) / scale,
        inside.mean() / 128.0,
        inside.std() / 32.0,
    ]


def learn(train, seed):
    samples = discover(train)
    if not samples:
        return None
    positives = {(i, *off) for i, _, _, _, off in samples}
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train]
    values = np.stack([g[::5, ::5] for g in gray])
    level = cv.threshold(values.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    rows = []
    for i, g in enumerate(gray):
        dark = cv.morphologyEx(
            np.uint8(g <= level), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        _, labels, stats, _ = cv.connectedComponentsWithStats(dark)
        for j in (
            np.flatnonzero((stats[1:, 4] >= 16) & (stats[1:, 4] < g.size * 0.02)) + 1
        ):
            x, y, w, h, _ = stats[j]
            if not x * y or x + w >= g.shape[1] or y + h >= g.shape[0]:
                continue
            mask = np.uint8(labels[y : y + h, x : x + w] == j)
            rows.append((features(g, mask, (x, y)), float((i, x, y) in positives)))
    if not rows:
        return None
    data, target = (
        torch.tensor(np.asarray(a), dtype=torch.float32)
        for a in zip(*rows, strict=True)
    )
    if target.min() == target.max():
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(data.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(800):
            idx = torch.randint(len(data), (256,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(data[idx])[:, 0], target[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def spaces(net, image, warning):
    x, y, w, h = cv.boundingRect(np.uint8(warning))
    if net is None or not w or w * h > warning.size * 0.2:
        return
    region = np.s_[max(0, y - 18) : y + h + 18, max(0, x - 18) : x + w + 18]
    gray = cv.cvtColor(image[region], cv.COLOR_BGR2GRAY)
    prior = warning[region]
    if not (~prior).any():
        return
    border = gray[~prior]
    level = cv.threshold(border, 0, 1, cv.THRESH_OTSU)[0]
    dark = border[border <= level]
    if not len(dark):
        return
    center = np.median(dark)
    spread = max(1, np.percentile(dark, 75) - np.percentile(dark, 25))
    for scale in (0.5, 1.0, 1.5, 2.0):
        island = np.uint8(gray <= center + scale * spread)
        _, labels, stats, _ = cv.connectedComponentsWithStats(island)
        for i in np.flatnonzero(stats[1:, 4] >= 16) + 1:
            a, b, c, d, area = stats[i]
            if not a * b or a + c >= gray.shape[1] or b + d >= gray.shape[0]:
                continue
            mask = labels == i
            if (prior & mask).sum() < 0.95 * area:
                continue
            z = features(gray, np.uint8(mask[b : b + d, a : a + c]), (a, b))
            score = net(torch.tensor(z, dtype=torch.float32)).sigmoid().item()
            rim = (cv.dilate(np.uint8(mask), np.ones((5, 5), np.uint8)) > 0) & ~mask
            full = np.zeros_like(warning)
            full[region] = mask
            yield scale, score, prior[rim].mean(), full
