"""Estimate abrupt displacement from normal paths with synthetic offsets."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .bridge import ends, measure


def trace(image, b):
    im = b.orient(image)
    boxes = ends(im, b.cut)
    if len(boxes) != 2:
        return None
    x = boxes[0][0] + boxes[0][2]
    w = max(1, round(b.width))
    if boxes[1][0] - x < 8 * w:
        return None
    mask, p, _ = measure(im, boxes, b.cut)
    if p is None:
        return None
    mass = mask.sum(0)
    y = (np.arange(len(mask)) @ mask) / np.maximum(1, mass)
    return x, w, np.array([y, mass])


def windows(t):
    _x, w, a = t
    p = np.lib.stride_tricks.sliding_window_view(a, 2 * w + 1, axis=1).transpose(
        1, 0, 2
    )[w:-w]
    ids = np.flatnonzero((p[:, 1].min(1) > 0.5 * w) & (p[:, 1].max(1) < 1.6 * w))
    return ids + 2 * w, p[ids, 0].astype("f") / w


def fit(data, seed):
    rng = np.random.default_rng(seed)
    rows = np.vstack([windows(t)[1] for t in data])
    n = 8192
    a = rows[rng.integers(len(rows), size=n)]
    dx = np.arange(a.shape[1]) - a.shape[1] // 2
    offset = rng.uniform(-1, 1, n)
    offset[::2] = 0
    center = rng.uniform(-dx[-1], dx[-1], (n, 1))
    step = np.clip(0.5 + (dx - center) / rng.uniform(1, 5, (n, 1)), 0, 1)
    noisy = a + step * offset[:, None]
    X = torch.tensor(np.diff(noisy), dtype=torch.float32)
    y = torch.tensor(
        offset * np.exp(-0.5 * (center[:, 0] / 2) ** 2), dtype=torch.float32
    )
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(X.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(120):
            loss = (model(X).flatten() - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def peak(t, model):
    if t is None:
        return (0, 0, 0)
    ids, a = windows(t)
    if not len(ids):
        return (0, 0, 0)
    d = (
        np.abs(np.diff(a)[:, t[1]])
        if model is None
        else np.abs(model(torch.from_numpy(np.diff(a))).detach().numpy().ravel())
    )
    i = d.argmax()
    j = ids[i]
    return float(d[i]), j + t[0], round(t[2][0, j - 1 : j + 2].mean())


@dataclass
class Step:
    bridge: object
    model: object
    limits: tuple
    names = ("step_difference", "step_learned")

    @classmethod
    def learn(cls, visible, train, val, seed):
        if visible is None or not len(val):
            return None
        b = visible.bridge
        data = [
            t for im in train if (t := trace(im, b)) is not None and len(windows(t)[0])
        ]
        if not data:
            return None
        model = fit(data, seed)
        healthy = data + [trace(im, b) for im in val]
        limits = tuple(max(peak(t, m)[0] for t in healthy) for m in (None, model))
        return cls(b, model, limits)

    def options(self, im, prior):
        if prior.any():
            return [prior, prior]
        return self.predict(trace(im, self.bridge), prior)

    def predict(self, t, prior):
        if t is None:
            return [prior, prior]
        out = []
        for m, limit in zip((None, self.model), self.limits, strict=True):
            score, x, y = peak(t, m)
            if score <= limit:
                out.append(prior)
                continue
            w = t[1]
            a = np.zeros(self.bridge.orient(prior).shape, "B")
            cv.ellipse(
                a,
                (int(x), y),
                (max(1, round(w / 3)), round(w * (1 + score) / 2)),
                0,
                0,
                360,
                1,
                -1,
            )
            out.append(self.bridge.orient(a).astype(bool))
        return out
