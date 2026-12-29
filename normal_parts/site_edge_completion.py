"""Reconstruct healthy opposing edges from artificially indented silhouettes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_package_surfaces as package


def trace(gray, level):
    contours = cv.findContours(
        np.uint8(gray > level + 3), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
    )[0]
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    if cv.contourArea(contour) < 0.25 * gray.size:
        return None
    mask = np.zeros_like(gray)
    cv.drawContours(mask, [contour], -1, 1, -1)
    sides = []
    for field in (mask, mask[::-1], mask.T, mask.T[::-1]):
        axis = np.flatnonzero(field.any(0))
        sides.append((axis, field[:, axis].argmax(0)))
    bounds = np.array([min(line) for _, line in sides])
    lines = np.array([np.interp(np.linspace(x[0], x[-1], 128), x, y) for x, y in sides])
    return np.clip(lines - bounds[:, None], 0, 90).astype("f"), bounds, sides


@torch.random.fork_rng(devices=[])
def train(lines, seed, steps=1300):
    torch.manual_seed(seed)
    x = torch.tensor(lines[:, :, 5:-5].reshape(-1, 118)).clip(max=40) / 10
    pos = torch.linspace(0, 1, 118)
    net = nn.Sequential(
        nn.Linear(236, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 118)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        idx = torch.randint(len(x), (128,))
        target = x[idx]
        opposite = x[idx ^ 1]
        center = torch.rand(128, 1)
        width = 0.02 + torch.rand(128, 1) * 0.21
        d = (1 - (pos - center).abs() / width).clamp_min(0)
        gap = (0.5 + torch.rand(128, 1) * 6) * d ** (0.02 + torch.rand(128, 1) * 1.3)
        gap[96:] = 0
        pred = net(torch.cat([(target + gap).clip(max=5), opposite], 1))
        loss = nn.functional.smooth_l1_loss(pred, target, beta=0.15)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def distance(net, shape, record):
    lines, bounds, _ = record
    a = torch.tensor(lines[:, 5:-5]).clip(max=50) / 10
    prediction = net(torch.cat([a, a[[1, 0, 3, 2]].clip(max=4)], 1)).numpy() * 10
    h, w = shape
    top, bottom, left, right = bounds
    x, y = np.arange(w), np.arange(h)
    result = np.full(shape, np.inf, "f")
    for k, line in enumerate(prediction):
        axis, start, end = (
            (x, left, w - 1 - right) if k < 2 else (y, top, h - 1 - bottom)
        )
        idx = np.linspace(start, end, 128)[5:-5]
        # At corners, rotation can make a scan hit the adjacent side.
        good = (idx > start + 0.12 * (end - start)) & (idx < end - 0.12 * (end - start))
        slope, offset = np.polyfit(idx[good], line[good], 1)
        residual = line[good] - idx[good] * slope - offset
        edge = np.interp(axis, idx[good], residual) + axis * slope + offset + bounds[k]
        if k < 2:
            d = (y[:, None] if k == 0 else h - 1 - y[:, None]) - edge
        else:
            d = (x if k == 2 else w - 1 - x) - edge[:, None]
        np.minimum(result, d, out=result)
    return result


def bend(shape, mask, sides):
    """Measure the sharpest inward bend along the affected span."""
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    k = np.argmin([y, shape[0] - y - h, x, shape[1] - x - w])
    axis, line = sides[k]
    z = cv.GaussianBlur(line.astype("f")[None], (13, 1), 2)[0]
    start, length = (x, w) if k < 2 else (y, h)
    j = 15
    inside = (axis[j:-j] >= start) & (axis[j:-j] < start + length)
    return np.max((2 * z[j:-j] - z[: -2 * j] - z[2 * j :])[inside], initial=0)


def fit(images, validation, seeds=(42, 7)):
    level = round(
        1.5
        * np.median(
            [
                np.median(
                    cv.cvtColor(im, cv.COLOR_BGR2GRAY)[
                        : max(1, round(im.shape[0] * 0.04))
                    ]
                )
                for im in images[::4]
            ]
        )
    )
    lines = []
    peak = 0
    deep = 0
    for collection in (images, validation):
        for im in collection:
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            record = trace(gray, level)
            if record is None:
                continue
            if collection is images:
                lines.append(record[0])
            size, mask = package.opening(gray, level)
            if not size:
                continue
            deep = max(deep, size)
            if package.interior(gray, level + 3)[mask].min() <= 5:
                peak = max(peak, size * bend(gray.shape, mask, record[2]))
    if len(lines) < 8 or not len(validation):
        return None
    return [(train(np.stack(lines), seed), level, peak, deep) for seed in seeds]


def extend(gray, level, base, d, pad, grow):
    near = cv.distanceTransform(np.uint8(~base), cv.DIST_L2, 5) < 14
    allowed = (d > -pad) & near
    n, labels = cv.connectedComponents(np.uint8(allowed & (gray < level + 3)))
    counts = np.bincount(labels[base], minlength=n)
    counts[0] = 0
    if not counts.max():
        return base
    region = labels == counts.argmax()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
    return base | ((cv.dilate(region.astype("B"), kernel) > 0) & allowed)


def propose(model, image, previous_area):
    net, level, peak, deep = model
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    size, base = package.opening(gray, level)
    if not size or (previous_area and size <= deep):
        return None
    record = trace(gray, level)
    if record is None:
        return None
    d = distance(net, gray.shape, record)
    margin = d[base].min()
    if margin > 9 or np.sum(base & (d > 4) & (gray < level)) < size * 0.5:
        return None
    if previous_area:
        # Only extend a localized warning that stops short of the learned edge.
        if margin <= 1 or previous_area > 0.03 * gray.size:
            return None
        return extend(gray, level, base, d, 0, 3)
    if size * bend(gray.shape, base, record[2]) <= peak:
        return None
    return extend(gray, level, base, d, 2, 4)
