"""Shared visual roles learned by matching locations across normal views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(im, side=32):
    a = (
        cv.resize(im, (side * 4, side * 4), interpolation=cv.INTER_AREA).astype("f")
        / 128
        - 1
    )
    x = a.reshape(side, 4, side, 4, 3).transpose(0, 2, 1, 3, 4)
    m = x.mean((2, 3))
    spread = x.std((2, 3))
    low = cv.blur(m, (3, 3))
    return np.concatenate([m, spread * 3, (m - low) * 2], axis=2).reshape(-1, 9)


def encoder(slots):
    return nn.Sequential(
        nn.Linear(9, 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, slots),
        nn.Softmax(-1),
    )


def affinity(q, ref):
    # Ratio between role frequency here and in the product as a whole
    return (q * (ref / ref.mean(0).clamp_min(1e-6))).sum(-1).clamp_min(1e-6)


@torch.random.fork_rng(devices=[])
def train(sources, seed, steps=600, slots=24, shuffle=False):
    torch.manual_seed(seed)
    net = encoder(slots)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(steps):
        a = sources[i % len(sources)]
        idx = torch.randperm(len(a))[:8]
        loc = torch.randperm(a.shape[1])[:256]
        z = net(a[idx[:, None], loc])
        avg = z[:4].mean(0)
        if shuffle:
            avg = avg[torch.randperm(len(avg))]
        score = affinity(z[4:], avg)
        loss = -score.log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def profiles(net, x):
    return torch.cat([net(a) for a in x.split(16)])


@torch.no_grad()
def clusters(sources, seed, slots=24):
    rng = torch.Generator().manual_seed(seed)
    x = torch.cat(
        [
            a.flatten(0, 1)[
                torch.randperm(a.shape[0] * a.shape[1], generator=rng)[:4096]
            ]
            for a in sources
        ]
    )
    c = x[torch.randperm(len(x), generator=rng)[:slots]]
    for _ in range(25):
        d = torch.cdist(x, c)
        ids = d.argmin(1)
        c = torch.stack(
            [
                x[ids == i].mean(0) if (ids == i).any() else center
                for i, center in enumerate(c)
            ]
        )
    return lambda a: nn.functional.one_hot(torch.cdist(a, c).argmin(-1), slots).float()


def reference(net, bank):
    z = profiles(net, bank).mean(0)
    return (z * len(bank) + z.mean(0)) / (len(bank) + 1)


def divergence(q, ref):
    return (
        (q * (q.clamp_min(1e-8).log() - ref.clamp_min(1e-8).log())).sum(-1).clamp_min(0)
    )


def surprise(q, ref):
    return -affinity(q, ref).log()


def index_map(shape, side=32):
    return cv.resize(
        np.arange(side * side, dtype=np.float32).reshape(side, side),
        shape[::-1],
        interpolation=cv.INTER_NEAREST,
    ).astype(int)


def cutoff(clean, displaced):
    """Maximize simulated Dice at one misplaced cell per 20 cells."""
    levels = torch.linspace(0, clean.max().clamp_min(0), 101)

    def rate(a):
        return torch.stack([(a > level).float().mean() for level in levels])

    tp, fp = rate(displaced), rate(clean)
    return float(levels[(tp / (1 + tp + 19 * fp)).argmax()])


class Atlas:
    def __init__(self, net, bank, valid, score=divergence):
        self.net = net
        self.ref = reference(net, bank)
        self.score = score
        q = profiles(net, valid)
        z = self.score(q, self.ref)
        self.limit = float(z.max())
        idx = torch.randperm(
            len(self.ref), generator=torch.Generator().manual_seed(2027)
        )
        self.low = cutoff(z, self.score(q[:, idx], self.ref))
        self.total = float((z - self.low).relu().sum(1).max())

    def fields(self, x):
        return self.score(profiles(self.net, x), self.ref)

    def masks(self, z, mode="mass"):
        if mode == "strict":
            return z > self.limit
        if mode == "peak":
            alarm = z.amax(1) > self.limit
        elif mode == "mass":
            alarm = (z - self.low).relu().sum(1) > self.total
        else:
            raise ValueError(mode)
        return (z > self.low) & alarm[:, None]

    def predict(self, image):
        q = torch.from_numpy(patches(image))[None]
        mask = self.masks(self.fields(q))[0].numpy()
        return mask[index_map(image.shape[:2])]
