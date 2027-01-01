"""Identify blocked openings and extra repeated parts from healthy radial views."""

import numpy as np
import torch

from .peak_set import discover
from .site_rim_gap import limits, sample


def innerfeatures(v, r):
    x = v[..., :r, :]
    return np.stack(
        [x.mean((-2, -1)), x.std((-2, -1)), x.mean(-1).std(-1), x.mean(-2).std(-1)], -1
    )


def train_inner(bank, r, seed):
    rng = np.random.default_rng(seed)
    x = bank.reshape(-1, *bank.shape[-2:])
    pos = x.copy()
    row = np.arange(r)[:, None]
    theta = np.arange(x.shape[-1]) * 2 * np.pi / x.shape[-1]
    d = row * np.cos(theta + rng.uniform(0, 2 * np.pi, (len(x), 1, 1)))
    ink = x[rng.permutation(len(x)), 2 * r : 3 * r, :]
    pos[:, :r] = np.where(
        abs(d + rng.uniform(-r / 2, r / 2, (len(x), 1, 1)))
        < rng.uniform(1, r, (len(x), 1, 1)),
        ink,
        x[:, :r],
    )
    t = torch.tensor(innerfeatures(np.stack([x, pos]), r))
    avg = t[0].mean(0)
    std = t[0].std(0).clamp_min(1)
    t = (t - avg) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            pred = net(t[:, torch.randint(len(x), (128,))])
            loss = nn.functional.softplus(torch.stack([pred[0], -pred[1]])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def infer(v):
        return net((torch.tensor(innerfeatures(v, r)) - avg) / std).numpy()

    return infer


class Opening:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        pop = discover(train[::8])
        if not pop.count or pop.separation <= 1:
            return None
        bank, cal = [
            np.stack([sample(im, pop, False)[1][: pop.count] for im in images])
            for images in (train, valid)
        ]
        bounds = limits(bank)
        if bounds is None:
            return None
        lo, hi = bounds
        r = round(lo / 2)
        if r < 2 or 3 * r > bank.shape[-2]:
            return None
        self = cls()
        self.pop = pop
        self.r = r
        self.lo = lo * pop.radius / 10
        self.hi = hi * pop.radius / 10
        self.net = train_inner(bank, r, seed)
        healthy = np.concatenate([bank, cal])
        self.cap = self.net(healthy).max()
        self.spread = innerfeatures(healthy, r)[..., 1].max()
        return self

    def options(self, image, prior):
        if prior.sum() > np.pi * (self.hi + 1) ** 2:
            return {}
        peaks, views = sample(image, self.pop, False)
        n = self.pop.count
        values = self.net(views[:n]).ravel() - self.cap
        contrast = innerfeatures(views[:n], self.r)[:, 1] - self.spread
        y, x = np.ogrid[: prior.shape[0], : prior.shape[1]]

        def disk(i, r):
            _, u, v = peaks[i]
            return (x - u) ** 2 + (y - v) ** 2 < r * r

        def center(scores, margin):
            i = scores.argmax()
            if scores[i] <= margin:
                return prior
            core = disk(i, self.lo)
            if prior.any() and (prior & core).sum() < 0.8 * core.sum():
                return prior
            return core

        def extra(m, filled):
            if not m.any() or peaks[n, 0] <= self.pop.cutoff:
                return m
            core = disk(n, self.lo)
            if filled and (core & m).sum() < 0.8 * core.sum():
                return m
            outer = disk(n, self.hi)
            if (outer & m).sum() > 0.5 * m.sum() and m.sum() < outer.sum():
                return m | outer
            return m

        neural = center(values, np.log(99))
        spread = center(contrast, 0)
        return {
            "raw": center(values, 0),
            "net": neural,
            "spread": spread,
            "extra": extra(prior, True),
            "unrestricted": extra(neural, False),
            "control": extra(spread, True),
            "selected": extra(neural, True),
        }


class OpeningReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_outline_color import OutlineReview

        prior = OutlineReview.learn(train, valid, seed)
        return cls(
            prior,
            Opening.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        return (
            self.model.options(image, prior).get("selected", prior)
            if self.model is not None
            else prior
        )
