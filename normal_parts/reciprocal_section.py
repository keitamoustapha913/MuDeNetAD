"""Learn to detect interrupted and overlapping spans at inspection resolution."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


@dataclass
class Trace:
    left: int
    mask: np.ndarray
    center: np.ndarray
    pad: int
    features: np.ndarray


def trace(image, gap, axis):
    """Match the dominant color along the span, independent of its hue."""
    if axis:
        image = image.swapaxes(0, 1)
    cols = np.flatnonzero(gap[0])
    if not len(cols):
        return None
    scale = image.shape[1] / gap.shape[1]
    left, right = round(cols[0] * scale), round((cols[-1] + 1) * scale)
    if right - left < 3:
        return None
    a = cv.blur(image[:, left:right], (3, 3)).astype("f")
    a -= a.mean(2, keepdims=True)
    strongest = np.linalg.norm(a, axis=2).argmax(0)
    v = np.median(a[strongest, np.arange(right - left)], 0)
    mask = (a @ v) > 0.5 * max(1, v @ v)
    width = mask.sum(0)
    pad = 2 * int(np.median(width))
    if not pad or len(width) <= 2 * pad:
        return None
    center = np.arange(len(mask)) @ mask / width.clip(1)
    diff = np.abs(np.diff(center))
    jump = np.maximum(np.r_[diff, 0], np.r_[0, diff])
    features = np.stack([width, jump], 1)[pad:-pad].astype("f")
    return Trace(left, mask, center, pad, features)


def fit(features, seed, steps=250):
    """Simulate absent, duplicated and displaced sections of healthy traces."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(features, dtype=torch.float32)
        width = x[:, 0].median().clamp_min(1)
        net = nn.Sequential(
            nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.025)
        for _ in range(steps):
            sample = x[torch.randint(len(x), (384,))]
            alt = sample.clone()
            alt[:128, 0] = 0
            alt[128:256, 0] += sample[256:, 0]
            alt[256:, 1] += width * (0.25 + torch.rand(128))
            logits = net(torch.cat([sample, alt]) / width).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.arange(len(logits)).ge(len(sample)).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def score(a):
        return net(torch.as_tensor(a) / width).flatten().numpy()

    return score


def outline(item, flags, normal_width, shape):
    if not flags.any():
        return None
    out = np.zeros(shape, bool)
    h, w = item.mask.shape
    if flags.all():
        out[:, item.left : item.left + w] = item.mask
        return out
    # Keep both ends of a local discontinuity together, including any overlap.
    indices = np.flatnonzero(flags) + item.pad
    left, right = indices[0], indices[-1] + 1
    if right - left > w / 2:
        return None
    if right - left < normal_width:
        margin = int(np.ceil((normal_width - (right - left)) / 2))
        left = max(1, left - margin)
        right = min(w - 1, right + margin)
    y = np.arange(h)[:, None]
    line = np.interp(
        np.arange(left, right),
        [left - 1, right],
        [item.center[left - 1], item.center[right]],
    )
    patch = abs(y - line) <= normal_width / 2
    patch |= item.mask[:, left:right]
    out[:, item.left + left : item.left + right] = patch
    return out


def compare(train, val, test, gap, axis, eligible, seed, *, with_width=False):
    n, k = len(train), len(train) + len(val)
    examples = []
    for i, photo in enumerate(list(train) + list(val)):
        item = trace(photo, gap[i], axis)
        if item is not None:
            examples.append((i, item.features))
    rows = [a for i, a in examples if i < n]
    if not rows:
        return ({}, None) if with_width else {}
    data = np.concatenate(rows)
    calibration = np.concatenate([a for _, a in examples])
    low, high = calibration.min(0), calibration.max(0)
    width = np.median(data[:, 0])
    score = fit(data, seed)
    limit = score(calibration).max()
    results = {"range": {}, "neural": {}}
    for i in np.flatnonzero(eligible):
        photo = test[i]
        item = trace(photo, gap[k + i], axis)
        if item is None:
            continue
        a = item.features
        shape = photo.shape[:2]
        for label, flags in [
            ("range", ((a < low) | (a > high)).any(1)),
            ("neural", score(a) > limit),
        ]:
            mask = outline(item, flags, width, shape[::-1] if axis else shape)
            if mask is not None:
                results[label][i] = mask.T if axis else mask
    return (results, float(width)) if with_width else results
