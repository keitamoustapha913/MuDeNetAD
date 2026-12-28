"""Predict occupied positions inside repeated supports from a visible span."""

from dataclasses import dataclass
from typing import NamedTuple

import cv2 as cv
import numpy as np
import torch

from .bridge import ends, measure
from .constellation import chroma


class Support(NamedTuple):
    crops: np.ndarray
    selected: int
    centers: np.ndarray
    step: np.ndarray
    color: np.ndarray
    coords: np.ndarray


def supports(image, b, spans=None):
    im = b.orient(image)
    boxes = ends(im, b.cut)
    if len(boxes) != 2:
        return
    lo = boxes[0][0] + boxes[0][2]
    hi = boxes[1][0]
    if hi - lo < b.gap * 0.5:
        return
    mask, _, color = measure(im, boxes, b.cut * 0.875)
    y, x = np.nonzero(mask)
    if not len(x):
        return
    k = round(min(im.shape[:2]) ** 0.5)
    region = cv.morphologyEx(
        (chroma(im) > b.cut).astype("B"), cv.MORPH_OPEN, np.ones((k, k), "B")
    )
    results = []
    for j, (u, v, w, h) in enumerate(boxes):
        direction = 1 - 2 * j
        near = x if j == 0 else hi - lo - 1 - x
        tip = np.median(y[near <= near.min() + b.width])
        pts = cv.findNonZero(region[v : v + h, u : u + w])
        if pts is None:
            return
        (cx, cy), (rw, rh), angle = cv.minAreaRect(pts)
        if abs(angle) > 45:
            rw, rh, angle = rh, rw, angle - np.sign(angle) * 90
        angle = np.deg2rad(angle)
        step = np.array([np.cos(angle), np.sin(angle)]) * direction
        across = np.array([-np.sin(angle), np.cos(angle)])
        mid = np.array([u + cx, v + cy]) + step * rw / 2
        count = len(b.pairs[np.argmin(abs(b.heights - rh))])
        if count < 2:
            return None
        centers = (
            mid + ((np.arange(count) - (count - 1) / 2) * b.pitch)[:, None] * across
        )
        chosen = np.argmin(abs(centers[:, 1] - tip))
        yy, xx = np.mgrid[
            -round(b.pitch / 2) : round(b.pitch / 2) + 1, -b.depth : round(3 * b.width)
        ]
        xy = centers[:, None, None, :] + step * xx[:, :, None] + across * yy[:, :, None]
        crops = cv.remap(
            im, xy.reshape(-1, xy.shape[2], 2).astype("f"), None, cv.INTER_LINEAR
        ).reshape(*xy.shape[:-1], 3)
        results.append(Support(crops, chosen, centers, step, color, xy))
    if spans is not None:
        points = np.column_stack((x + lo, y))
        spans.extend(local_span(z, points) for z in results)
    return results


def contrast(z):
    a = z.crops.astype("f")
    return a[z.selected] - np.delete(a, z.selected, 0).mean(0, dtype=np.float64)


def region(bank, b):
    delta = np.stack([contrast(z)[:, : b.depth] for row in bank for z in row])
    sig = np.linalg.norm(delta.mean(0), axis=-1)
    m = sig > sig.max() * 0.5
    _, lab, stats, _ = cv.connectedComponentsWithStats(m.astype("B"))
    if len(stats) < 2:
        return None
    return lab == 1 + stats[1:, 4].argmax()


def describe(rg, col):
    data = np.concatenate((rg, rg - np.roll(rg, 1, axis=2)), axis=2)
    v = (
        np.percentile(data, [10, 25, 50, 75, 90], axis=1)
        .transpose(1, 0, 2)
        .reshape(len(rg), -1)
    )
    return np.column_stack([v, np.tile(col, (len(rg), 1))]).astype("f")


def features(z, reg):
    return describe(z.crops[:, :, : reg.shape[1]][:, reg].astype("f"), z.color)


def fit(bank, reg, seed):
    a = np.vstack([features(z, reg) for row in bank for z in row])
    y = np.concatenate(
        [np.arange(len(z.crops)) == z.selected for row in bank for z in row]
    )
    x = torch.from_numpy(a)
    truth = torch.from_numpy(y.astype("f"))
    mean = x.mean(0)
    std = x.std(0).clamp_min(1)
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.size(1), 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        for _ in range(300):
            logits = model((x - mean) / std).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, std, reg


@torch.no_grad()
def score(net, z):
    model, m, s, r = net
    g = z.crops[z.selected]
    yy, xx = np.nonzero(r)
    spacing = max(1, round(len(g) / 10))
    offsets = np.arange(-2, 3) * spacing
    q, e = np.meshgrid(offsets, offsets)
    dy, dx = q.ravel(), e.ravel()
    rg = g[
        (dy[:, None] + yy).clip(0, len(g) - 1),
        (dx[:, None] + xx).clip(0, g.shape[1] - 1),
    ].astype("f")
    x = describe(rg, z.color)
    return model((torch.from_numpy(x) - m) / s).max().item()


def masks(z, b, reg, shape):
    a, slot, ctr, step, col, xy = z
    pts = xy[slot]
    p = pts[:, : b.depth][reg]
    out = np.zeros(shape, "B")
    cv.fillConvexPoly(out, cv.convexHull(np.rint(p).astype("i")), 1)
    d = np.linalg.norm(a[slot] - col, axis=2)
    lo = max(0, b.depth - round(b.pitch))
    columns = np.nonzero(d[:, lo:] < np.ptp(col) * 0.25)[1]
    if not len(columns):
        return out > 0, out > 0
    start = columns.min() + lo
    yy = np.nonzero(d[:, start : start + max(1, round(b.width))] < np.ptp(col) * 0.25)[
        0
    ]
    normal = np.array([-step[1], step[0]]) * np.sign(step[0])
    center = ctr[slot] + (np.median(yy) - len(pts) // 2) * normal
    end = center + (start - b.depth) * step
    poly = (
        np.array([center, end, end, center])
        + np.array([1, 1, -1, -1])[:, None] * normal * b.width / 2
    )
    window = out > 0
    cv.fillConvexPoly(out, np.rint(poly).astype("i"), 1)
    return window, out > 0


def at_opening(z, depth, points):
    """Does most of the warning fall in the exposed part of this slot crop?"""
    height, width = z.crops.shape[1:3]
    relative = points - z.centers[z.selected]
    along = relative @ z.step
    across = relative @ np.array([-z.step[1], z.step[0]])
    inside = (along >= 0) & (along < width - depth) & (abs(across) < height / 2)
    return 2 * inside.sum() > len(points)


def local_span(z, points):
    basis = np.stack([z.step, z.step[::-1] * [-1, 1]])
    xy = (points - z.centers[z.selected]) @ basis.T
    return xy, np.linalg.norm(z.centers[0] - z.centers[1])


def signature(xy, pitch):
    return np.log1p(np.r_[abs(xy.mean(0)), xy.std(0), abs(xy).min(0)] / pitch)


def examples(bank, seed, window):
    """A tip alone needs completion. Shifted, distant, full and completed spans do not."""
    rng = np.random.default_rng(seed)
    for xy, pitch in bank:
        x = xy[:, 0]
        lo, hi = x.min(), x.max()
        length = rng.uniform(0.25, 1.5) * pitch
        if hi - lo < 2 * length:
            continue
        start = rng.uniform(lo + length, hi - length)
        tip = xy[x <= lo + length]
        middle = xy[(x >= start) & (x <= start + length)]
        if not len(middle):
            continue
        for index, a in enumerate(
            (
                tip,
                tip + [0, pitch * rng.choice([-1, 1])],
                middle,
                xy,
                np.vstack([tip, window]),
            )
        ):
            yield signature(a, pitch), index == 0


def train_gate(bank, seed, window):
    raw = list(examples(bank, seed, window))
    if not raw:
        return None
    features, labels = zip(*raw, strict=True)
    x = torch.tensor(np.stack(features), dtype=torch.float32)
    y = torch.tensor(labels)
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.size(1), 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(200):
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x).flatten(), y.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def needs_completion(gate, z, points):
    x = signature(*local_span(z, points))
    return gate(torch.as_tensor(x, dtype=torch.float32)).item() > 0


@dataclass
class Contact:
    bridge: object
    net: tuple
    limits: np.ndarray
    tilt: float
    gate: torch.nn.Module | None = None
    names = (
        "contact_window",
        "contact_extent",
        "contact_aligned",
        "contact_supported",
        "contact_learned",
    )

    @classmethod
    def learn(cls, visible, train, val, seed):
        if visible is None or not len(train) or not len(val):
            return None
        b = visible.bridge
        spans = []
        bank = [row for im in train if (row := supports(im, b, spans)) is not None]
        held = [row for im in val if (row := supports(im, b)) is not None]
        if not bank or not held:
            return None
        reg = region(bank, b)
        if reg is None:
            return None
        net = fit(bank, reg, seed)
        limits = np.min([[score(net, z) for z in row] for row in held], 0).clip(max=0)
        tilt = max(abs(z.step[1]) for row in bank + held for z in row)
        window = np.argwhere(reg)[:, ::-1] - [reg.shape[1], reg.shape[0] // 2]
        return cls(b, net, limits, tilt, train_gate(spans, seed, window))

    def options(self, im, prior):
        points = None
        if prior.any():
            b = self.bridge
            area = (2 * round(b.pitch / 2) + 1) * round(3 * b.width)
            if self.gate is None and prior.sum() > area:
                return [prior] * len(self.names)
            points = np.argwhere(b.orient(prior))[:, ::-1]
        row = supports(im, self.bridge)
        if row is None:
            return [prior] * len(self.names)
        out = [prior.copy() for _ in self.names]
        for z, limit in zip(row, self.limits, strict=True):
            if score(self.net, z) >= limit:
                continue
            window, extent = masks(
                z, self.bridge, self.net[-1], self.bridge.orient(prior).shape
            )
            if points is not None:
                if abs(z.step[1]) <= self.tilt:
                    fixed = len(points) <= area and at_opening(
                        z, self.bridge.depth, points
                    )
                    if fixed:
                        out[3] |= self.bridge.orient(window)
                    if self.gate is not None and needs_completion(self.gate, z, points):
                        out[4] |= self.bridge.orient(window)
                continue
            out[0] |= self.bridge.orient(window)
            out[1] |= self.bridge.orient(extent)
            if abs(z.step[1]) <= self.tilt:
                out[2] |= self.bridge.orient(extent)
                out[3] |= self.bridge.orient(extent)
                out[4] |= self.bridge.orient(extent)
        return out
