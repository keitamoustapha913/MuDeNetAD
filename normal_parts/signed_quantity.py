"""Orient an additive measurement using normal occupancy and refine its local response."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .conserved import Conserved, support


def orient(a):
    # Positive excursions should correspond to rare local observations.
    d = a - a.mean(0)
    return 1 if (d * d * d).mean() >= 0 else -1


def refine(x, initial, seed, steps=500):
    # A local correction must preserve the initial measurement's spatial variation.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        features = torch.from_numpy(x)
        target = torch.from_numpy(initial)
        for _ in range(steps):
            i = torch.randint(len(x), (16,))
            base = target[i]
            adjust = model(features[i]).squeeze(-1)
            y = base + adjust
            totals = y.sum(1)
            blocks = y.reshape(-1, 4, 8, 4, 8).sum((2, 4))
            loss = (
                totals.var() / blocks.var(0).sum().clamp_min(0.001)
                + 0.25 * adjust.square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def corrected(model, x, base):
    return (
        base
        + torch.cat(
            [model(b).squeeze(-1) for b in torch.from_numpy(x).split(16)]
        ).numpy()
    )


class Signed:
    def __init__(self, x, val, seed):
        self.prior = Conserved(x, val)
        if not len(self.prior.ratios):
            self.net = None
            return
        axis = self.prior.axes[:, 0]
        a = x @ axis
        self.axis = axis * orient(a) / max(a.std(0).mean(), 1e-6)
        self.center = (x @ self.axis).mean(0)
        base = x @ self.axis - self.center
        self.net = refine(x, base, seed)
        train = corrected(self.net, x, base)
        self.offset = train.mean(0)
        self.std = train.std(0)
        self.area = support(self.std.reshape(32, 32))
        self.limit = float(
            np.max(
                abs(
                    (
                        corrected(self.net, val, val @ self.axis - self.center)
                        - self.offset
                    ).sum(1)
                )
            )
        )

    def maps(self, x, shape):
        if self.net is None:
            return {}, {}
        out = {}
        info = {}
        before = self.prior.predict(x, shape)
        base = x @ self.axis - self.center
        after = corrected(self.net, x[None], base[None])[0] - self.offset
        for name, diff, area, std, active in (
            (
                "base",
                base,
                self.prior.region[0],
                self.prior.spread[:, 0] / max(self.prior.spread[:, 0].mean(), 1e-6),
                "support1" in before,
            ),
            ("net", after, self.area, self.std, abs(after.sum()) > self.limit),
        ):
            if not active:
                continue
            deficit = bool(diff.sum() < 0)
            info[name] = deficit
            local = (diff > 2 * std).reshape(32, 32)
            occupied = (diff > std).reshape(32, 32)
            free = area & ~occupied
            for key, mask in [
                ("broad", area),
                ("signed", area if deficit else local),
                ("free", free if deficit else local),
                ("reverse", local if deficit else area),
            ]:
                if mask.any():
                    out[name + "_" + key] = (
                        cv.resize(np.float32(mask), shape[::-1]) > 0.5
                    )
        return out, info
