"""Learn normal relationships among color, texture and location by shuffling patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_neighbor import outline


def features(im):
    a = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    z = np.dstack(
        [
            cv.resize(
                abs(g - cv.blur(g, (s, s))), a.shape[1::-1], interpolation=cv.INTER_AREA
            )
            for s in (3, 7, 17)
        ]
    )
    y, x = np.indices(a.shape[:2], dtype="f")
    return np.dstack(
        (
            cv.blur(a, (3, 3)),
            cv.blur(a - np.roll(a, 1, axis=2), (3, 3)),
            np.log1p(cv.blur(z, (3, 3))),
            y,
            x,
        )
    ).astype("f")


def fit(train, seed):
    rng = np.random.default_rng(seed)
    bank = np.vstack(
        [
            features(im).reshape(-1, 11)[
                rng.integers(0, round(im.shape[0] / 4) * round(im.shape[1] / 4), 1024)
            ]
            for im in train[::2]
        ]
    )
    x = torch.from_numpy(bank)
    avg = x.mean(0)
    std = x.std(0).clamp_min(0.01)
    x = (x - avg) / std
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.008)
        for _ in range(900):
            a = x[torch.randint(len(x), (1024,))]
            b = a.clone()
            b[:512, 6:9] = a[:512, 6:9].roll(1, 0)
            b[512:, 9:] = a[512:, 9:].roll(1, 0)
            u, v = model(torch.cat([a, b])).chunk(2)
            loss = nn.functional.softplus(u).mean() + nn.functional.softplus(-v).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), avg, std


@torch.no_grad()
def field(im, m):
    net, avg, std = m
    return net((torch.from_numpy(features(im)) - avg) / std).numpy()[:, :, 0]


def peaks(p):
    return np.array([cv.blur(p, (s, s)).max() for s in (1, 3, 7, 13)])


@torch.no_grad()
def confirm(im, m, p):
    net, avg, std = m
    y, x = np.unravel_index(cv.blur(p, (3, 3)).argmax(), p.shape)
    a = features(im)[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].reshape(-1, 11)
    r = (torch.from_numpy(a) - avg) / std
    d = torch.linspace(-1.6, 1.6, 7)
    f = r.repeat(49, 1, 1)
    f[:, :, 9:] = torch.cartesian_prod(d, d)[:, None, :]
    return float(net(f).mean(1).min())


def candidates(p, limits, prior):
    active = peaks(p) > limits
    if not active.any():
        return [prior] * 3
    local = outline(cv.blur(p, (3, 3)), prior.shape, 0.25)
    broad = outline(cv.blur(p, (7, 7)), prior.shape, 0.25)
    mask = broad if active[-1] else local
    return [
        mask,
        mask if active.sum() >= 2 else prior,
        mask if active.sum() >= 3 else prior,
    ]


@dataclass
class Shuffle:
    model: tuple
    limits: np.ndarray
    names = ("shuffle_any", "shuffle_pair", "shuffle_three", "shuffle_location")

    @classmethod
    def learn(cls, train, val, seed):
        if not len(train) or not len(val) or min(train[0].shape[:2]) < 4:
            return None
        model = fit(train, seed)
        limits = np.max([peaks(field(im, model)) for im in val], 0)
        return cls(model, limits)

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        p = field(im, self.model)
        variants = candidates(p, self.limits, prior)
        supported = variants[-1].any() and confirm(im, self.model, p) > np.log(3)
        return [*variants, variants[-1] if supported else prior]
