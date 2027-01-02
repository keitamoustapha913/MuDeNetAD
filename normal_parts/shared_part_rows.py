"""Find a repeated spacing and inspect the two parts at that scale."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_texture_body import bodies


def rectify(mask, axis):
    points = np.argwhere(mask)[:, ::-1].astype("f")
    corners = cv.boxPoints(cv.minAreaRect(points))
    sides = np.diff(corners, axis=0)[:2]
    sides /= np.maximum(1, np.linalg.norm(sides, axis=1, keepdims=True))
    u = sides[np.argmax(abs(sides @ axis))]
    if u @ axis < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    basis = np.stack([u, v], axis=1)
    xy = points @ basis
    lo, hi = np.percentile(xy, [0.25, 99.75], axis=0)
    return ((lo + hi) / 2) @ basis.T, basis, hi - lo + 1


def pair(mask, x, k, axis):
    labels, ids, _, centers = bodies(mask, k)
    if len(ids) != 2:
        return []
    results = []
    for j in np.argsort(centers @ axis):
        center, basis, size = rectify(labels == ids[j], axis)
        w, h = np.rint(size).astype(int)
        grid = np.indices((h, w))[::-1].transpose(1, 2, 0)
        coords = (grid - [(w - 1) / 2, (h - 1) / 2]) @ basis.T + center
        patch = cv.remap(x, coords.astype("f"), None, cv.INTER_LINEAR)
        if results:
            patch = patch[:, ::-1]
        results.append((patch, center, basis, size))
    return results


def spacing(profiles, margin):
    if not profiles:
        return None
    scores = {}
    for lag in range(2, int(np.median([len(r) for r in profiles]) / 2) + 1):
        values = []
        for r in profiles:
            if len(r) < 2 * (lag + margin):
                continue
            a = r[margin : -margin - lag]
            b = r[margin + lag : len(r) - margin]
            a = a - a.mean()
            b = b - b.mean()
            values.append(a @ b / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))
        if len(values) >= len(profiles) / 4:
            scores[lag] = float(np.median(values))
    peaks = [
        i
        for i in scores
        if scores[i] > 0.5 and scores.get(i - 1, 1) < scores[i] >= scores.get(i + 1, 1)
    ]
    return max(peaks, key=scores.get) if peaks else None


def samples(regions, step, border):
    if len(regions) != 2:
        return None
    profiles = []
    for patch, *_ in regions:
        n = int(np.rint((len(patch) - border) / step))
        if n < 2 or n > len(patch):
            return None
        profiles.append(
            np.stack(
                [
                    cv.resize(row, (8, 1), interpolation=cv.INTER_AREA)[0]
                    for row in np.array_split(patch, n)
                ]
            )
        )
    if len(profiles[0]) != len(profiles[1]):
        return None
    return np.stack(profiles).astype("f") / 255


@torch.random.fork_rng(devices=[])
def model(groups, seed, shuffled):
    torch.manual_seed(seed)
    y = torch.from_numpy(np.concatenate([g.reshape(-1, 8) for g in groups]))
    x = torch.from_numpy(np.concatenate([g[::-1].reshape(-1, 8) for g in groups]))
    net = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 8))
    if shuffled:
        x = x[torch.randperm(len(x))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(400):
        loss = (net(x) - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(group):
        return net(torch.from_numpy(group[::-1].copy())).numpy()

    return predict


def outline(shape, regions, values, cut, material):
    result = np.zeros(shape, bool)
    if (values > cut).sum() != 1:
        return result
    side, row = np.unravel_index(values.argmax(), values.shape)
    _, center, basis, size = regions[side]
    yy, xx = np.indices(shape)
    q = (np.stack([xx, yy], -1) - center) @ basis / size
    if side:
        q[:, :, 0] *= -1
    u, v = (q + 0.5).transpose(2, 0, 1)
    low, high = material
    n = values.shape[1]
    return (u >= low) & (u < high) & (v >= row / n) & (v < (row + 1) / n)


class Rows:
    def __init__(self, images, xs, n, body, seed):
        self.body = body
        self.step = None
        self.limits = {}
        if not body.active:
            return
        regions = [self.extract(im, x) for im, x in zip(images, xs, strict=True)]
        profiles = [patch.mean(1) for group in regions[:n] for patch, *_ in group]
        self.step = spacing(profiles, body.base.k // 2)
        if self.step is None:
            return
        self.border = float(np.median([len(r) % self.step for r in profiles]))
        groups = [samples(g, self.step, self.border) for g in regions]
        train = [g for g in groups[:n] if g is not None]
        valid = [g for g in groups[n:] if g is not None]
        self.matches = len(train), len(valid)
        if len(train) < 0.8 * n or len(valid) < 0.8 * (len(images) - n):
            return
        typical = np.concatenate([g.reshape(-1, 8) for g in train]).mean(0)
        ids = np.flatnonzero(typical > typical.mean())
        if not len(ids):
            return
        self.material = ids.min() / 8, (ids.max() + 1) / 8
        self.predictors = {
            "average_row": lambda g: typical,
            "shuffled_row": model(train, seed, True),
            "paired_row": model(train, seed, False),
        }
        # A peak stays visible when perspective moves a colored strip sideways.
        self.predictors["peak_average"] = self.predictors["average_row"]
        self.predictors["peak_paired"] = self.predictors["paired_row"]
        self.errors = {}
        for name, predict in self.predictors.items():
            self.errors[name] = float(
                np.mean([abs(predict(g) - g).mean() for g in valid])
            )
            self.limits[name] = max(
                self.scores(g, predict, name).max() for g in train + valid
            )

    def extract(self, im, x):
        return pair(
            self.body.predict(im), x, self.body.base.k, self.body.base.axes[:, 0]
        )

    def scores(self, g, predict, name):
        if name.startswith("peak_"):
            return predict(g).max(-1) - g.max(-1)
        return (predict(g) - g).mean(-1)

    def locate(self, im, x):
        if not self.limits:
            return {}
        regions = self.extract(im, x)
        g = samples(regions, self.step, self.border)
        return {
            name: None
            if g is None
            else outline(
                x.shape,
                regions,
                self.scores(g, predict, name),
                self.limits[name],
                self.material,
            )
            for name, predict in self.predictors.items()
        }
