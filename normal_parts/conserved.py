"""Estimate additive visual quantities conserved under changes in object placement."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .masked_mosaic import patches


def inputs(im, side=32):
    grid = patches(im, side)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") / 128
    planes = []
    for n in (3, 9, 21):
        detail = abs(gray - cv.blur(gray, (n, n)))
        planes.append(cv.resize(detail, (side, side), interpolation=cv.INTER_AREA) * 10)
    return torch.cat(
        [grid, torch.from_numpy(np.dstack(planes).reshape(side * side, 3))], 1
    )


def learn(groups, seed):
    # A single soft visual vocabulary must reconstruct patches from every collection.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.cat([g.flatten(0, 1)[::11] for g in groups])
        mu, sd = x.mean(0), x.std(0).clamp_min(0.01)
        x = (x - mu) / sd
        enc = nn.Sequential(
            nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.Softmax(-1)
        )
        centers = nn.Parameter(x[torch.randperm(len(x))[:64]].clone())
        optim = torch.optim.AdamW([*enc.parameters(), centers], lr=0.005)
        for _ in range(1600):
            a = x[torch.randint(len(x), (1024,))]
            p = enc(a)
            loss = (p @ centers - a).square().mean() + 0.04 * p.square().sum(1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        return enc.eval(), mu, sd


@torch.no_grad()
def encode(model, bank):
    net, mu, sd = model
    return torch.cat([net((x - mu) / sd) for x in bank.split(16)]).numpy()


def stats(x):
    # Compare variance of whole-image counts to independent 8x8 block draws.
    n = len(x)
    sums = x.reshape(n, 4, 8, 4, 8, -1).sum((2, 4), dtype=np.float64).reshape(n, 16, -1)
    centered = sums - sums.mean(0)
    total = centered.sum(1)
    flat = centered.reshape(n * 16, -1)
    return total.T @ total / n, flat.T @ flat / n


def directions(x):
    actual, mixed = stats(x)
    d, v = np.linalg.eigh(mixed)
    good = d > max(d[-1] * 1e-4, 1e-9)
    basis = v[:, good] / np.sqrt(d[good])
    _, rotation = np.linalg.eigh(basis.T @ actual @ basis)
    return basis @ rotation


def ratio(x, axes):
    actual, mixed = stats(x)
    return ((actual @ axes) * axes).sum(0) / np.maximum(
        ((mixed @ axes) * axes).sum(0), 1e-9
    )


def support(weight):
    # Fill the spatial support where the learned quantity varies across good views.
    u = np.uint8(255 * weight / max(weight.max(), 1e-8))
    _, bw = cv.threshold(u, 0, 1, cv.THRESH_OTSU)
    contours = cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return np.zeros_like(u, bool)
    hull = cv.convexHull(np.vstack(contours))
    return cv.fillConvexPoly(np.zeros_like(u), hull, 1) > 0


class Conserved:
    def __init__(self, x, val, control=False):
        axes = directions(x)
        if control:
            axes = np.eye(x.shape[-1])
        values = ratio(val, axes)
        order = values.argsort()[:8]
        self.ratios = values[order]
        self.axes = axes[:, order].astype("f")
        a = x @ self.axes
        self.mean = a.mean(0)
        self.spread = a.std(0)
        self.region = [support(u.reshape(32, 32)) for u in self.spread.T]
        sums = (val @ self.axes - self.mean).sum(1)
        self.limit = abs(sums).max(0).clip(1e-5)

    def predict(self, x, shape):
        diff = x @ self.axes - self.mean
        delta = diff.sum(0)
        z = abs(delta) / self.limit
        result = {}
        for count in (1, 4, 8):
            if not len(z):
                continue
            j = z[:count].argmax()
            if z[j] <= 1:
                continue
            residual = (diff[:, j] * np.sign(delta[j])).reshape(32, 32)
            local = residual > self.spread[:, j].reshape(32, 32) * 2
            for kind, mask in [("support", self.region[j]), ("local", local)]:
                if mask.any():
                    result[kind + str(count)] = (
                        cv.resize(np.float32(mask), shape[::-1]) > 0.5
                    )
        return result
