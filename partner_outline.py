"""Estimate an absent partner relative to the exposed end of its connection."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.bridge import discover, ends, measure
from normal_parts.constellation import chroma
from normal_parts.paired_instances import rectangles


def descriptor(rect, core, row, side):
    (cx, cy), (w, h), angle = rect
    if abs(angle) > 45:
        w, h = h, w
    x, _, width, _ = core
    edge = x + width - 1 if side else x
    return np.array([w, h, (edge - cx) * (1 if side else -1), cy - row])


def examples(im, cut, bright):
    cores = ends(im, cut)
    bodies = rectangles(im, bright)
    if len(cores) != 2 or len(bodies) != 2:
        return None
    measured = measure(im, cores, cut)
    if measured is None or measured[1] is None:
        return None
    mask, rows, _ = measured
    return np.stack(
        [descriptor(bodies[j], cores[j], rows[j], j) for j in range(2)]
    ), mask.shape[1]


def train_pairs(pairs, seed):
    data = torch.tensor(pairs, dtype=torch.float32)
    mean = data.mean((0, 1))
    scale = data.std((0, 1), unbiased=False).clamp_min(1)
    x = (data - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 4))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(240):
            loss = nn.functional.l1_loss(net(x), x.flip(1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(features):
        v = torch.as_tensor(features, dtype=torch.float32)
        return (net((v - mean) / scale) * scale + mean).numpy()

    return predict


def trace(image, core, side, gap, cut):
    x, _, w, _ = core
    # Trace outward from the surviving body in a consistent direction.
    strip = image[:, :x][:, ::-1] if side else image[:, x + w :]
    if strip.shape[1] < gap:
        return None
    binary = cv.morphologyEx(
        np.uint8(chroma(strip) > cut / 2), cv.MORPH_OPEN, np.ones((3, 3), "B")
    )
    _, ids, stats, _ = cv.connectedComponentsWithStats(binary)
    if len(stats) < 2:
        return None
    k = 1 + stats[1:, 2].argmax()
    if stats[k, 2] < gap:
        return None
    yy, xx = np.nonzero(ids == k)
    thickness = max(1, round(len(xx) / stats[k, 2]))
    if xx.min() > thickness:
        return None
    row = np.median(yy[xx < xx.min() + thickness])
    tip = np.median(yy[xx > xx.max() - thickness])
    return row, x - 1 - xx.max() if side else x + w + xx.max(), tip


@dataclass
class Partner:
    axis: int
    cut: float
    bright: float
    gap: int
    pairs: np.ndarray
    predict: object

    @classmethod
    def fit(cls, train, seed):
        found = discover(train, seed)
        if found is None:
            return None
        cut, axis = found
        sample = np.vstack([im[::8, ::8].max(2) for im in train])
        bright = cv.threshold(sample, 0, 1, cv.THRESH_OTSU)[0]
        rows = [
            r
            for im in train
            if (r := examples(im.swapaxes(0, 1) if axis else im, cut, bright))
            is not None
        ]
        if len(rows) < max(2, 0.9 * len(train)):
            return None
        pairs, gaps = zip(*rows, strict=True)
        pairs = np.stack(pairs)
        return cls(axis, cut, bright, min(gaps), pairs, train_pairs(pairs, seed))

    def options(self, image):
        im = image.swapaxes(0, 1) if self.axis else image
        cores = ends(im, self.cut)
        bodies = rectangles(im, self.bright)
        if len(cores) != 1 or len(bodies) != 1:
            return {}
        side = int(bodies[0][0][0] > im.shape[1] / 2)
        link = trace(im, cores[0], side, self.gap, self.cut)
        if link is None:
            return {}
        row, x, y = link
        features = descriptor(bodies[0], cores[0], row, side)
        result = {}
        for name, (w, h, dx, dy) in [
            ("copy", features),
            ("learned", self.predict(features)),
        ]:
            cx = x - dx * (1 if side else -1)
            cy = y + dy
            yy, xx = np.ogrid[: im.shape[0], : im.shape[1]]
            mask = (abs(xx - cx) <= w / 2) & (abs(yy - cy) <= h / 2)
            result[name] = mask.T if self.axis else mask
        return result
