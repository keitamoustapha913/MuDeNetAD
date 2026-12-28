"""Discover optional connected materials from local color consistency."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def codes(im):
    b, g, r = cv.split(cv.blur(im, (3, 3)).astype(np.int32))
    return ((r - g + 256) // 8) * 64 + (b - g + 256) // 8


def fit(train, seed, k=8):
    ids = []
    for im in train[::6]:
        a = codes(im)[::3, ::3]
        ids.extend(
            [(a[:, 1:] * 4096 + a[:, :-1]).ravel(), (a[1:] * 4096 + a[:-1]).ravel()]
        )
    pairs, count = np.unique(np.concatenate(ids), return_counts=True)
    i, j = np.divmod(pairs, 4096)
    w = torch.from_numpy(count.astype("f") ** 0.5)
    x = torch.from_numpy(
        (np.indices((64, 64)).reshape(2, -1).T.astype("f") - 31.5) / 12
    )
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, k))
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(500):
            p = model(x).softmax(1)
            ids = torch.multinomial(w, 1024, replacement=True)
            a = p[i[ids]]
            b = p[j[ids]]
            mass = a.mean(0)
            loss = (
                -(a * b).sum(1).mean()
                + (mass * mass.clamp_min(1e-8).log()).sum() * 0.45
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model(x).argmax(1).numpy().astype("B")


def components(labels, j, opening, closing):
    m = (labels == j).astype("B")
    if opening:
        m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((3, 3), "B"))
    if closing:
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    _, lab, stats, _ = cv.connectedComponentsWithStats(m)
    top = np.argsort(-stats[1:, 4]) + 1
    sizes = np.zeros(2, "f")
    sizes[: min(len(top), 2)] = stats[top[:2], 4]
    return sizes, lab == top[1] if len(top) > 1 else None


def profile(labels):
    out = np.zeros((8, 2), "f")
    for i in np.unique(labels):
        out[i] = components(labels, i, False, True)[0]
    return out


def optional(rows):
    top = rows.max(0)
    return np.flatnonzero(
        (top[:, 0] > 5 * top[:, 1]) & (np.median(rows[:, :, 0], 0) < top[:, 0] * 0.5)
    )


def sizes(labels, groups):
    return np.array(
        [
            [components(labels, j, True, cl)[0][1] for cl in (False, True)]
            for j in groups
        ]
    )


@dataclass
class Satellite:
    lut: np.ndarray
    groups: np.ndarray
    limits: np.ndarray
    names = ("satellite_open", "satellite_close", "satellite_both")

    @classmethod
    def learn(cls, train, val, seed):
        if not len(train) or not len(val) or min(train[0].shape[:2]) < 5:
            return None
        lut = fit(train, seed)
        groups = optional(np.stack([profile(lut[codes(im)]) for im in val]))
        if not len(groups):
            return None
        limits = np.max(
            [sizes(lut[codes(im)], groups) for seq in (train[1::6], val) for im in seq],
            0,
        )
        return cls(lut, groups, limits)

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        return self.review(self.lut[codes(im)], prior)

    def review(self, labels, prior):
        out = [prior.copy() for _ in self.names]
        for j, limit in zip(self.groups, self.limits, strict=True):
            a, x = components(labels, j, True, False)
            b, y = components(labels, j, True, True)
            if a[1] > 1.5 * max(limit[0], 1):
                out[0] |= x
            if b[1] > 1.5 * max(limit[1], 1):
                out[1] |= y
                if x is not None and a[1] > 1.5 * max(limit[0], 1) and (x & y).any():
                    out[2] |= y
        return out
