"""Predict the expected extent of one mobile part from its partner."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense, extent_mass
from .extent_sets import modes, proposals


def fit_partner(lengths, seed):
    """Use ordered and reversed normal pairs to learn both directions."""
    pairs = torch.tensor(np.asarray(lengths), dtype=torch.float32)
    pairs = torch.cat([pairs, pairs.flip(1)])
    scale = pairs.std(unbiased=False).clamp_min(1)
    center = pairs.mean()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        x = (pairs - center) / scale
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(250):
            loss = nn.functional.smooth_l1_loss(net(x[:, :1]), x[:, 1:], beta=0.15)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), float(center), float(scale)


@torch.no_grad()
def predict(model, observed):
    net, center, scale = model
    x = torch.tensor(observed, dtype=torch.float32).flip(-1)
    return (
        net(((x - center) / scale).unsqueeze(-1)).squeeze(-1) * scale + center
    ).numpy()


def repair(record, limits, patterns, partner, shape):
    expected, tol, third = limits
    scores, observed, grid = record
    if scores[2] > third:
        return extent_dense.outline(shape, record, limits, patterns)
    ends = observed[:2]
    if partner is None:
        nearest = abs(ends[:, None] - expected).argmin(1)
        targets = expected[1 - nearest[::-1]]
    else:
        targets = predict(partner, ends)
    # A novel length makes an unreliable context. Prefer the familiar partner.
    familiar = abs(ends[:, None] - expected).min(1) <= tol
    mask = np.zeros(shape, np.uint8)
    y = np.flatnonzero(patterns[-1][:, int(np.mean(expected))])
    if len(y):
        for i, (a, b) in enumerate(zip(ends, targets, strict=True)):
            if abs(a - b) <= tol or not familiar[1 - i]:
                continue
            lo, hi = np.clip([a, round(float(b))], 0, grid.shape[2] - 1)
            u, v = y.min(), y.max()
            poly = grid[i, [u, u, v, v], [lo, hi, hi, lo]]
            cv.fillConvexPoly(mask, np.rint(poly).astype(np.int32), 1)
    return mask.astype(bool)


@dataclass
class Span:
    dense: tuple
    limits: tuple
    partner: tuple
    material: object
    weak: float
    low: float

    @classmethod
    def learn(cls, train, val, seed):
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        rows = [
            (im, p)
            for im in train
            if (p := extent_dense.teachers(im, sizes)) is not None
        ]
        if len(rows) < 2:
            return None
        images, pairs = zip(*rows, strict=True)
        pairs = np.stack(pairs)
        dense = extent_dense.train(images, pairs, seed)
        records = [extent_dense.observe(im, dense) for im in val]
        limits = extent_dense.calibrate(records)
        if np.ptp(limits[0]) <= 2 * limits[1]:
            return None
        partner = fit_partner([r[1][:2] for r in records], seed)
        material = extent_mass.material(images, pairs, seed)
        weak = min(r[0][1] for r in records)
        low = min(extent_mass.mass(material, im) for im in val)
        print(
            "spans",
            seed,
            sizes,
            len(rows),
            limits,
            predict(partner, limits[0]),
            flush=True,
        )
        return cls(dense, limits, partner, material, weak, low)

    def options(self, im, prior, region, *, record=None):
        if record is None:
            record = extent_dense.observe(im, self.dense)
        dense = extent_dense.outline(prior.shape, record, self.limits, self.dense[-1])
        neural = repair(record, self.limits, self.dense[-1], self.partner, prior.shape)
        missing = (
            record[0][1] < self.weak and extent_mass.mass(self.material, im) < self.low
        )
        return [
            prior | dense,
            prior | neural,
            region if missing else prior | dense,
            region if missing else prior | neural,
        ]
