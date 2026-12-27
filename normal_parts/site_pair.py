"""Learn the path between recurring supports from either attachment alone."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends, measure


@dataclass
class PathView:
    heights: np.ndarray
    centers: np.ndarray
    color: np.ndarray
    left: int
    right: int
    path: np.ndarray
    width: float

    def inputs(self):
        return np.r_[self.heights, self.color, self.width, self.right - self.left]


def view(im, cut, axis):
    if axis:
        im = im.swapaxes(0, 1).copy()
    boxes = ends(im, cut)
    if len(boxes) != 2:
        return None
    parts = measure(im, boxes, cut)
    if parts is None or parts[1] is None:
        return None
    mask, _, color = parts
    (x, y, w, h), (u, v, _, d) = boxes
    centers = np.array([y + h / 2, v + d / 2])
    heights = np.array([h, d])
    counts = mask.sum(0)
    valid = np.flatnonzero(counts)
    if len(valid) < 2:
        return None
    mean = np.arange(len(mask)) @ mask / counts.clip(1)
    t = np.linspace(0, 1, 32)
    line = np.interp(t * (mask.shape[1] - 1), valid, mean[valid])
    path = (line - np.interp(t, [0, 1], centers)) / np.interp(t, [0, 1], heights)
    return PathView(heights, centers, color, x + w, u, path, float(np.median(counts)))


def arrays(views):
    x = np.stack([a.inputs() for a in views]).astype("f")
    path = np.stack([a.path for a in views]).astype("f")
    return torch.from_numpy(x), torch.from_numpy(path)


def fit(views, seed, steps=500):
    x, y = arrays(views)
    center = x.mean(0)
    scale = x.std(0).clamp_min(1.0)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(x.shape[1] + 1, 32),
                    nn.SiLU(),
                    nn.Linear(32, 32),
                    nn.SiLU(),
                    nn.Linear(32, 32),
                )
                for _ in range(2)
            ]
        )
        opt = torch.optim.AdamW(nets.parameters(), lr=0.004)
        z = (x - center) / scale
        for _ in range(steps):
            i = torch.randint(len(x), (64,))
            loss = 0
            for net, edge in zip(nets, (0, -1), strict=True):
                features = torch.cat([z[i], y[i, edge, None] * 4], 1)
                loss = loss + nn.functional.smooth_l1_loss(
                    net(features), y[i], beta=0.025
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return nets.eval(), center, scale


@torch.no_grad()
def predict(model, views):
    nets, center, scale = model
    x, y = arrays(views)
    z = ((x - center) / scale).clamp(-3, 3)
    path = torch.stack(
        [
            net(torch.cat([z, y[:, edge, None] * 4], 1))
            for net, edge in zip(nets, (0, -1), strict=True)
        ],
        1,
    )
    diff = (path[:, 0] - path[:, 1]).abs()
    opposite = torch.stack(
        [(path[:, 0, -1] - y[:, -1]).abs(), (path[:, 1, 0] - y[:, 0]).abs()], 1
    )
    scores = torch.stack(
        [diff.mean(1), opposite.min(1).values, (path - y[:, None]).abs().mean((1, 2))],
        1,
    )
    size = torch.tensor(np.stack([v.heights for v in views]), dtype=torch.float32)
    width = torch.tensor([v.width for v in views]).clamp_min(1.0)
    t = torch.linspace(0, 1, y.shape[1])
    pixels = (diff * (size[:, :1] * (1 - t) + size[:, 1:] * t)).mean(1)
    direct = (y[:, 0] - y[:, -1]).abs() * size.mean(1)
    extra = torch.stack([pixels, pixels / width, direct], 1)
    return torch.cat([scores, extra], 1).numpy(), path.numpy()


def straight(v):
    return np.repeat(v.path[[0, -1], None], len(v.path), axis=1)


def outline(shape, axis, v, paths, margin):
    height, width = shape[::-1] if axis else shape
    result = np.zeros((height, width), np.uint8)
    t = np.linspace(0, 1, paths.shape[-1])
    center = np.interp(t, [0, 1], v.centers)
    scale = np.interp(t, [0, 1], v.heights)
    curves = center + paths * scale
    x = np.linspace(v.left, v.right - 1, len(t))
    pad = margin * v.width
    top = np.stack([x, curves.min(0) - pad], 1)
    bottom = np.stack([x, curves.max(0) + pad], 1)[::-1]
    cv.fillPoly(result, [np.rint(np.vstack([top, bottom])).astype("i")], 1)
    return result.T > 0 if axis else result > 0
