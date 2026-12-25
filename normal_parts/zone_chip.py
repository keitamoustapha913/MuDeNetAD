"""Recognize partial loss of width in aligned components using normal-only edits."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .zone_direction import crops, inputs


def parts(model, image):
    for tile, mat in crops(model, image, minimum=0.6):
        yield tile[20:61, 10:71], mat


def footprint(rows, channels):
    """Average across both orientations and find a widened terminal region."""
    hi, lo, span = channels
    a = np.stack(rows)
    occupancy = (a[:, :, :, hi].astype("f") - a[:, :, :, lo] > span * 0.45).mean(0)
    w = (occupancy + occupancy[:, ::-1] + occupancy[::-1] + occupancy[::-1, ::-1]) / 4
    width = w.sum(0)
    center = np.median(width[25:36])
    peak = 31 + width[31:].argmax()
    if center <= 0 or width[peak] < 1.25 * center:
        return None
    start = peak
    while start > 31 and width[start - 1] > 1.25 * center:
        start -= 1
    w[:, :start] = 0
    return (w > 0.16).astype("f")


def edit(t, r, channels):
    """Narrow a widened end and fill the removed margins with nearby background."""
    t = t.copy()
    if r.random() < 0.5:
        t = t[:, ::-1].copy()
    if r.random() < 0.5:
        t = t[::-1].copy()
    hi, lo, span = channels
    delta = t[:, :, hi].astype("f") - t[:, :, lo]
    mask = delta > 0.5 * span
    x = np.arange(61)
    y = np.arange(41)[:, None] - 20
    width = mask.sum(0)
    center = np.median(width[25:36])
    end = (width > center * 1.25) & (x > 30)
    if not end.any():
        return t, 0
    k = width[31:].argmax() + 31
    left = max(k - 6, 32)
    h = width[k] * r.uniform(0.54, 0.84)
    a = r.uniform(-0.08, 0.08) * h
    edge = (
        (abs(y - a) > h * 0.5 + r.normal(0, 0.6, (41, 61)))
        & (x >= left)
        & (delta > span * 0.16)
    )
    if edge.sum() < 10:
        return t, 0
    alpha = cv.GaussianBlur(
        cv.dilate(np.uint8(edge), np.ones((3, 3), "uint8")).astype("f"), (5, 5), 0.85
    )
    fill = t[np.where(y > 0, 39, 1).ravel()]
    t = np.uint8(t * (1 - alpha[:, :, None]) + fill * alpha[:, :, None])
    return t, 1


def fit(rows, channels, seed, steps=650):
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 20, 3, 2, 1),
        nn.BatchNorm2d(20),
        nn.SiLU(),
        nn.Conv2d(20, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(24 * 6 * 8, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        batch = [
            edit(rows[k], r, channels) if i < 16 else (rows[k], 0)
            for i, k in enumerate(r.integers(len(rows), size=40))
        ]
        x, y = map(np.stack, zip(*batch))
        v = net(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 128 - 1).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(v, torch.Tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(model, net, image):
    rows = list(parts(model, image))
    if not rows:
        return -np.inf, None
    x = inputs([t for t, m in rows])
    logits = (
        net(torch.cat([x, x.flip(2), x.flip(3), x.flip((2, 3))]))
        .view(2, 2, -1)
        .mean(1)
        .numpy()
    )
    side, i = np.unravel_index(logits.argmax(), logits.shape)
    tile, mat = rows[i]
    mat[:, 2] -= [10, 20]
    if side:
        mat[0] *= -1
        mat[0, 2] += 60
        tile = tile[:, ::-1]
    return float(logits[side, i]), (tile, mat)


class ZoneChip:
    completion = None

    @classmethod
    def learn(cls, model, train, validation, seed, *, complete_ends=False):
        if model is None:
            return None
        rows = [t for im in train[::3] for t, _ in parts(model, im)]
        if len(rows) < 32:
            return None
        self = cls()
        self.model = model
        self.region = footprint(rows, model.channels)
        if self.region is None or not self.region.any():
            return None
        self.net = fit(rows, model.channels, seed)
        scores = [response(model, self.net, im)[0] for im in validation]
        usable = [s for s in scores if np.isfinite(s)]
        if not usable:
            return None
        if complete_ends:
            from .end_completion import EndCompletion, contrast

            self.completion = EndCompletion.fit(
                contrast(np.stack(rows), model.channels), seed
            )
        self.limit = max(0, max(usable))
        return self

    def predict(self, image):
        score, item = response(self.model, self.net, image)
        if score <= self.limit:
            return None
        tile, mat = item
        if self.completion is not None:
            from .end_completion import contrast

            mask = self.completion.project(
                contrast(tile, self.model.channels), mat, image.shape[:2]
            )
            if mask is not None:
                return mask
        hi, lo, span = self.model.channels
        color = tile[:, :, hi].astype("f") - tile[:, :, lo]
        # Align the terminal crop with the remaining material along the axis.
        extent = np.flatnonzero((color[16:25] > span * 0.5).sum(0) >= 5)
        if not len(extent):
            return None
        mat[0, 2] += np.nonzero(self.region)[1].max() - extent.max()
        mask = (
            cv.warpAffine(
                self.region, cv.invertAffineTransform(mat), image.shape[1::-1]
            )
            > 0.5
        )
        return mask if mask.any() else None
