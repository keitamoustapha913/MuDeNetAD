"""Rank ambiguous endpoints by learned distributions of shaft brightness."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_sets import modes, proposals
from .site_rod import candidates, examples, views


def sections(v, ix, n=6):
    r = v.shape[2] // 2
    a = np.take_along_axis(
        v[:, :, r // 2 : 2 * r - r // 2 + 1, :],
        ix[:, :, None, None] + np.arange(n),
        axis=3,
    )
    return a.astype("f").mean(2) / 128 - 1


def profiles(v, ix):
    # Sort within each window so thread phase cannot identify the endpoint.
    return np.sort(np.stack([sections(v, ix + i) for i in range(6)]), axis=-1)


def healthy(v, w):
    return profiles(v, np.tile([w + 1, 1], (len(v), 1)))


def fit(x, s):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        a = torch.from_numpy(x)
        net = nn.Sequential(nn.Linear(a.shape[-1], 8), nn.SiLU(), nn.Linear(8, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(250):
            z = a[torch.randint(len(a), (32,))] + torch.randn(32, 1, 1) * 0.15
            q = net(z)[:, :, 0]
            loss = nn.functional.softplus(q[:, 1] - q[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def rank(net, bank):
    return net(torch.from_numpy(bank)).numpy()[..., 0].mean(0)


def width(v):
    """Return the last head index before sampling the shaft at width + 1."""
    r = v.shape[2] // 2
    profile = np.median(v[:, 0], 0).mean(0)
    return int((profile[r : 2 * r] - profile[r + 2 : 2 * r + 2]).argmax() + r + 1)


def locate(v):
    r = v.shape[2] // 2
    z = v[:, :, r - r // 3 - 1 : r + r // 3 + 2, :].mean(2)
    return (z[:, :, 3 : r + 4] - z[:, :, : r + 1]).argmax(2) + 2


def project(m, ends, j, z, w, r):
    u = ends[j] - ends[1 - j]
    u /= np.linalg.norm(u)
    side = u[::-1] * [1, -1]
    origin = ends[j] - u * z
    corners = [origin + u * i + side * h for i, h in [(0, r), (w, r), (w, -r), (0, -r)]]
    a = np.zeros_like(m, "B")
    cv.fillConvexPoly(a, np.rint(corners).astype("i"), 1)
    return a.astype(bool)


@dataclass
class Direction:
    net: object
    radius: int
    length: int
    accuracy: float
    names = ("direction_mean", "direction_rank", "direction_extent")

    @classmethod
    def learn(cls, rod, train, val, seed):
        if rod is None or rod.radius < 12 or not len(train) or not len(val):
            return None
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        bank = examples(train[::3], sizes, rod.radius)
        checks = examples(val, sizes, rod.radius)
        if min(len(bank), len(checks)) < 16:
            return None
        return cls.build(np.stack(bank), np.stack(checks), seed)

    @classmethod
    def build(cls, bank, checks, seed):
        r = bank.shape[2] // 2
        length = width(bank)
        net = fit(healthy(bank, length).reshape(-1, 2, 6), seed)
        scores = rank(net, healthy(checks, length))
        accuracy = float((scores[:, 0] > scores[:, 1]).mean())
        if accuracy < 0.8:
            return None
        return cls(net, r, length, accuracy)

    def options(self, im, m):
        pair = candidates(m, self.radius)
        if pair is None:
            return [m] * len(self.names)
        labels, ends = pair
        v = views(im, ends, [0, 0], self.radius)[None]
        ix = locate(v)
        bank = profiles(v, ix)
        avg = bank.mean((0, 3))[0]
        control = labels == (1 + avg.argmax()) if avg[0] != avg[1] else m
        score = rank(self.net, bank)[0]
        if score[0] == score[1]:
            return [control, m, m]
        j = int(score.argmax())
        return [
            control,
            labels == j + 1,
            project(m, ends, j, ix[0, j], self.length, self.radius),
        ]
