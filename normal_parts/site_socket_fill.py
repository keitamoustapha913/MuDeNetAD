"""Learn where an occupied cell differs from its empty neighbors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_aligned_support import Registration
from .site_span_attachment import Attachment


def split(row, bridge):
    if len(row) != 2 or row[0][0] != row[1][0]:
        return None
    n = len(bridge.pairs[row[0][0]])
    pitch = round(bridge.pitch)
    tiles = np.stack([t for _, t, _ in row])
    _, h, w, _ = tiles.shape
    offset = (h - n * pitch) // 2
    if n < 2 or pitch < 1 or offset < 0:
        return None
    cells = tiles[:, offset : offset + n * pitch].reshape(2, n, pitch, w, 3)
    return cells, offset


def examples(bridge, registration, train):
    full, empty = [], []
    for image in train:
        im = bridge.orient(image)
        row = list(registration.aligned(im, bridge))
        sample = split(row, bridge)
        if sample is None:
            continue
        link = Attachment.locate(im, bridge)
        if link is None:
            continue
        tops = np.array([b[1] for b in link.boxes])
        heights = np.array([b[3] for b in link.boxes])
        pairs = bridge.pairs[row[0][0]]
        slots = abs((link.points - tops) / heights - pairs).argmin(0)
        if slots[0] != slots[1]:
            continue
        for side in sample[0]:
            full.append(side[slots[0]])
            empty.extend(np.delete(side, slots[0], axis=0))
    return np.float32(full), np.float32(empty)


def region(full, empty):
    # Find the largest stable contrast between the two pseudo-labelled groups.
    diff = (full.mean(0) - empty.mean(0)) / np.sqrt(1 + full.var(0) + empty.var(0))
    score = cv.blur(np.linalg.norm(diff, axis=2), (5, 5))
    n, _, stats, _ = cv.connectedComponentsWithStats(
        (score > score.max() / 2).astype("B")
    )
    if n < 2:
        return None
    return tuple(map(int, stats[1 + stats[1:, 4].argmax(), :4]))


def encode(tiles, rect):
    x, y, w, h = rect
    patches = np.stack(
        [
            cv.resize(t[y : y + h, x : x + w], (10, 6), interpolation=cv.INTER_AREA)
            for t in tiles
        ]
    )
    return torch.from_numpy(patches).float().flatten(1) / 127.5 - 1


def fit(full, empty, rect, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(180, 48), nn.SiLU(), nn.Linear(48, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        x = encode(np.concatenate([full, empty]), rect)
        labels = torch.arange(len(x)) < len(full)
        for _ in range(600):
            ids = torch.randint(len(x), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[ids]).flatten(), labels[ids].float()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def complete(prior, matrix, shape, center, pitch, width):
    yy, xx = np.where(prior)
    local = (np.column_stack([xx, yy]) - matrix[:, 2]) @ matrix[:, :2]
    h, w = shape
    inside = (local >= 0).all(1) & (local[:, 0] < w) & (local[:, 1] < h)
    if not inside.any():
        return prior
    cx, cy = center
    d, r = max(1, round(pitch / 2)), max(1, round(width / 2))
    tile = np.zeros(shape, "B")
    tile[max(0, cy - r) : cy + r, max(0, cx - d) : cx + d] = 1
    out = cv.warpAffine(tile, matrix, prior.shape[::-1], flags=cv.INTER_NEAREST) > 0
    if np.ptp(local[:, 1]) <= pitch:
        return out | prior
    # A proposal crossing cells can follow a background edge. Restore its
    # longitudinal extent along the expected approach to the empty cell.
    line = np.zeros_like(prior, dtype="B")

    def point(u):
        return tuple(np.rint(matrix @ np.array([int(u), cy, 1])).astype(int))

    cv.line(
        line,
        point(local[:, 0].min()),
        point(local[:, 0].max()),
        1,
        max(1, round(width)),
    )
    return out | (line > 0)


@dataclass
class Contact:
    registration: Registration
    rect: tuple
    net: nn.Module

    @classmethod
    def learn(cls, bridge, train, seed, registration=None):
        reg = registration or Registration.learn(train, bridge)
        if reg is None:
            return None
        full, empty = examples(bridge, reg, train)
        if len(full) < 2:
            return None
        rect = region(full, empty)
        if rect is None:
            return None
        return cls(reg, rect, fit(full, empty, rect, seed))

    @torch.no_grad()
    def predict(self, bridge, image, prior):
        if not prior.any() or prior.sum() > bridge.pitch**2:
            return prior
        row = list(self.registration.aligned(bridge.orient(image), bridge))
        sample = split(row, bridge)
        if sample is None:
            return prior
        cells, offset = sample
        features = encode(cells.reshape(-1, *cells.shape[2:]), self.rect)
        scores = self.net(features).numpy().reshape(2, -1)
        side = int(scores.max(1).argmin())
        slot = scores[1 - side].argmax()
        if scores[side].max() > -4 or scores[1 - side, slot] < 4:
            return prior
        x, y, w, h = self.rect
        center = round(x + w / 2), round(offset + slot * cells.shape[2] + y + h / 2)
        _, tile, matrix = row[side]
        out = complete(
            prior.T if bridge.axis else prior,
            matrix,
            tile.shape[:2],
            center,
            bridge.pitch,
            bridge.width,
        )
        return out.T if bridge.axis else out
