"""Estimate which surface appearances naturally attract ridge responses."""

import numpy as np
import torch
from torch import nn

from .luster import Luster, peaks, regions, sums, votes


def context(im, pts):
    r = np.arange(-20, 21, 4)
    y = (pts[:, 0, None, None] + r[None, :, None]).clip(0, len(im) - 1)
    x = (pts[:, 1, None, None] + r[None, None, :]).clip(0, im.shape[1] - 1)
    a = im[y, x].astype("f")
    gray = a.mean(3)
    q = np.percentile(gray, [10, 25, 50, 75, 90], axis=(1, 2)).T
    return np.float32(
        np.column_stack(
            [a.mean((1, 2)) / 128, a.std((1, 2)) / 32, q / 128, np.diff(q, axis=1) / 32]
        )
    )


def practice(train, seed, nets=None):
    rng = np.random.default_rng(seed)
    bank = []
    for im in train:
        if nets is None:
            pts, _ = peaks(im)
        else:
            a = votes(im, nets)["average"]
            pool = sums(a)
            center = np.array(np.unravel_index(pool.argmax(), a.shape))
            pts = np.argwhere(a > 0)
            pts = pts[(np.abs(pts - center) <= 20).all(1)]
        if not len(pts):
            continue
        if nets is None:
            selected = pts[rng.integers(len(pts), size=128)]
        else:
            weights = a[tuple(pts.T)].astype(float)
            selected = pts[rng.choice(len(pts), size=16, p=weights / weights.sum())]
        random = rng.integers(im.shape[:2], size=(len(selected), 2))
        bank.append(np.stack([context(im, selected), context(im, random)]))
    if not bank:
        return None
    return torch.from_numpy(np.concatenate(bank, axis=1))


def fit(bank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(bank.shape[2], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(800):
            z = net(bank[:, torch.randint(bank.shape[1], (256,))])
            loss = (
                nn.functional.softplus(z[0]).mean()
                + nn.functional.softplus(-z[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def evaluate_context(im, a, nets):
    opts = regions(im, a, controls=False)
    pts = np.argwhere(a > 0)
    pts = pts[opts["near"][tuple(pts.T)]]
    if not len(pts):
        return None, None
    f = torch.from_numpy(context(im, pts))
    weights = a[tuple(pts.T)]
    z = np.array([np.average(net(f).numpy().ravel(), weights=weights) for net in nets])
    return z, opts["body"]


class ContextCheck:
    def __init__(self, train, val, seeds, hard=False):
        self.base = Luster.learn(train, val, seeds)
        if self.base is None:
            self.nets = []
            self.limits = {}
            return
        if hard:
            bank = practice(train, seeds[0], self.base.nets)
            self.nets = [fit(bank, s) for s in seeds] if bank is not None else []
        else:
            self.nets = [fit(practice(train, s), s) for s in seeds]
        self.limits = self.base.limits
        self.last = None

    @torch.no_grad()
    def masks(self, im):
        self.last = None
        if not self.nets:
            return {}
        a = votes(im, self.base.nets)["average"]
        if sums(a).max() <= self.limits["average"]:
            return {}
        z, body = evaluate_context(im, a, self.nets)
        if z is None:
            return {}
        self.last = z.tolist()
        return {
            k: body
            for k, score in [
                ("first", z[0]),
                ("second", z[1]),
                ("both", z.min()),
                ("mean", z.mean()),
            ]
            if score > 0
        }


def confirmed(first, second):
    a = first.get("both")
    b = second.get("both")
    if a is None or b is None or not np.any(a & b):
        return {}
    return {"primary": a, "secondary": b, "intersection": a & b, "union": a | b}


class PairedContext:
    def __init__(self, train, val, starts=(42, 7, 13, 31)):
        if len(set(starts)) != 4 or len(starts) != 4:
            raise ValueError("Four different starts required")
        self.models = [
            ContextCheck(train, val, pair, hard=True)
            for pair in (starts[:2], starts[2:])
        ]
        self.limits = [m.limits for m in self.models]

    def masks(self, im):
        first, second = [m.masks(im) for m in self.models]
        return confirmed(first, second)


class ContextInspector:
    """Replace the Luster contrast decision while retaining earlier stages."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7, 13, 31)):
        from .scale_coherence import CoherenceInspector

        return cls(
            CoherenceInspector.learn(train, val, seed),
            PairedContext(train, val, starts),
        )

    def predict(self, im):
        previous = self.prior.predict(im)
        if previous.any():
            return previous
        return self.model.masks(im).get("primary", previous)
