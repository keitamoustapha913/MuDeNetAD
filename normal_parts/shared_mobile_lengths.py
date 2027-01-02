"""Learn paired extents of elongated items left over after mobile discovery."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def segments(image, points, space):
    r = space.radius
    mask = (image - space.mean > space.cutoff).astype("B") & space.region.astype("B")
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    for x, y, score in points:
        if score >= 0:
            cv.circle(mask, (int(x), int(y)), round(0.85 * r), 0, -1)
    out = []
    for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        if len(contour) < 2 * r:
            continue
        (cx, cy), (w, h), angle = cv.minAreaRect(contour)
        if h > w:
            w, h, angle = h, w, angle + 90
        area = cv.contourArea(contour)
        if w > 2 * r and w > h * 1.6 and area > r * r * 0.65:
            out.append((round(w), round(h), int(area), cx, cy, angle))
    return sorted(out, reverse=True)


def extract(image, segment):
    width, _, _, cx, cy, a = segment
    angle = np.deg2rad(a)
    y, x = np.mgrid[-16:17, -48:49].astype("f")
    x = x * width / 64
    return cv.remap(
        image,
        (cx + x * np.cos(angle) - y * np.sin(angle)).astype("f"),
        (cy + x * np.sin(angle) + y * np.cos(angle)).astype("f"),
        cv.INTER_LINEAR,
    )


def lengths(rows, radius):
    widths = [round(v[0]) for row in rows for v in row]
    if not widths:
        return None
    hist = np.bincount(widths)
    peaks = []
    for _ in range(2):
        peak = int(hist.argmax())
        if not hist[peak]:
            return None
        peaks.append(peak)
        hist[max(0, peak - radius) : peak + radius + 1] = 0
    sizes = np.array(sorted(peaks))
    tolerance = max(1, radius // 4)
    together = sum(
        all(any(abs(v[0] - s) <= tolerance for v in row) for s in sizes) for row in rows
    )
    return sizes if together > len(rows) / 2 else None


def direction(crops):
    # Align asymmetric ends without labeling either end of any example.
    a = crops.astype("f")
    a = a - a.mean((1, 2), keepdims=True)
    asym = a - a[:, :, ::-1]
    power = asym[:, 9:24, 16:30].mean((1, 2))
    for _ in range(10):
        axis = np.mean(asym * np.sign(power)[:, None, None], axis=0)
        power = (asym * axis).mean((1, 2))
    return np.mean(
        (crops.astype("f") - crops[:, :, ::-1]) * np.sign(power)[:, None, None], axis=0
    )


def encode(crops, axis):
    flip = (crops * axis).mean((1, 2)) < 0
    aligned = crops.copy()
    aligned[flip] = crops[flip, :, ::-1]
    small = np.stack(
        [cv.resize(a, (32, 12), interpolation=cv.INTER_AREA) for a in aligned]
    )
    return torch.tensor(small, dtype=torch.float32) / 128 - 1, flip


@torch.random.fork_rng(devices=[])
def train(x, dist, radius, seed, steps=250):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Flatten(), nn.Linear(384, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    near = dist <= max(1, radius // 4)
    ids = np.flatnonzero(near | (dist >= round(radius * 0.6)))
    labels = torch.tensor(near).float()
    for _ in range(steps):
        batch = ids[torch.randint(len(ids), (64,)).numpy()]
        a = x[batch]
        if torch.rand(()) > 0.5:
            a = a.flip(1)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(a).flatten(), labels[batch]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def ends(shape, pair, flips, sizes, thickness):
    """Mark the extent difference at the free end of each ambiguous match."""
    out = np.zeros(shape, "B")
    widths = pair[:, 0]
    short = widths < sizes[0] - (sizes[1] - sizes[0]) / 3
    if not short.any() and (widths.min() < sizes.mean() <= widths.max()):
        return out.astype(bool)
    for i, (length, _, _, cx, cy, a) in enumerate(pair):
        if short.any() and not short[i]:
            continue
        reference = widths[1 - i] if short.any() else length
        target = sizes[0] if reference >= sizes.mean() else sizes[1]
        angle = np.deg2rad(a)
        u = np.array([np.cos(angle), np.sin(angle)]) * (-1 if flips[i] else 1)
        # Both intervals share the aligned start. Their difference is centered
        # half a target length beyond the measured midpoint.
        mid = [cx, cy] + u * target / 2
        corners = cv.boxPoints(
            (tuple(mid), (float(abs(length - target)), float(thickness)), float(a))
        )
        cv.fillConvexPoly(out, corners.round().astype("i"), 1)
    return out.astype(bool)


@dataclass
class Pairs:
    sizes: np.ndarray
    axis: np.ndarray
    net: nn.Module
    radius: int

    @classmethod
    def learn(cls, images, rows, radius, seed):
        sizes = lengths(rows, radius)
        if sizes is None:
            return None
        crops = np.stack(
            [extract(im, v) for im, row in zip(images, rows, strict=True) for v in row]
        )
        w = np.array([v[0] for row in rows for v in row])
        dist = abs(w[:, None] - sizes).min(1)
        if not (dist >= round(radius * 0.6)).any():
            return None
        axis = direction(crops)
        x, _ = encode(crops, axis)
        return cls(sizes, axis, train(x, dist, radius, seed), radius)

    def options(self, image, row):
        r = self.radius
        eligible = np.array(
            [v for v in row if self.sizes[0] / 2 <= v[0] <= self.sizes[1] + r * 0.55]
        )
        if len(eligible) < 2:
            return {}
        x, flip = encode(np.stack([extract(image, v) for v in eligible]), self.axis)
        score = self.net(x).flatten().numpy()
        result = {}
        for name, value in [
            ("length", -abs(eligible[:, 0, None] - self.sizes).min(1)),
            ("neural", score),
        ]:
            ids = np.argsort(-value)[:2]
            if name == "neural" and score[ids].min() < 0:
                continue
            warning = ends(
                image.shape, eligible[ids], flip[ids], self.sizes, round(0.85 * r)
            )
            if warning.any():
                result[name] = warning
                if name == "length":
                    result["strength"] = float(value[ids].min())
        return result
