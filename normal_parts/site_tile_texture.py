"""Localize atypical patches inside automatically discovered materials."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .repeatable import interior
from .site_region_transfer import full, probabilities


def tiles(im):
    a = cv.cvtColor(im, cv.COLOR_BGR2YCrCb).astype("f")

    def pool(x):
        return cv.resize(x, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)

    y = a[:, :, 0]
    z = pool(a)
    f = np.dstack(
        [
            z,
            np.log1p(np.sqrt((pool(a * a) - z * z).clip(0))),
            np.log1p(
                pool(np.dstack([abs(y - cv.blur(y, (s, s))) for s in (3, 9, 23)]))
            ),
        ]
    )
    return np.dstack((f, cv.blur(f, (3, 3)), cv.blur(f, (7, 7))))


def tilefit(a, seed, context=None):
    from torch import nn

    mu = a.mean(0)
    d, u = np.linalg.eigh(np.cov(a.T))
    mat = (u / np.sqrt(d + 0.01)).astype("f")
    samples = torch.from_numpy((a - mu) @ mat)
    conditions = torch.from_numpy(context) if context is not None else None
    dims = a.shape[1] + (context.shape[1] if context is not None else 0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(dims, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(600 if conditions is None else 1200):
            idx = torch.randint(len(a), (512,))
            x = samples[idx]
            noise = torch.randn_like(x) * torch.rand((len(x), 1))
            fake = x + noise * (2 if conditions is None else 1.5)
            if conditions is not None:
                # A plausible patch can be abnormal at a different location.
                fake[:256] = x[torch.randperm(len(x))[:256]]
                context_batch = conditions[idx] * 4
                x = torch.cat([x, context_batch], 1)
                fake = torch.cat([fake, context_batch], 1)
            loss = (
                nn.functional.softplus(net(x)).mean()
                + nn.functional.softplus(-net(fake)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mu, mat, net.eval()


@torch.no_grad()
def tilemap(model, a):
    mu, mat, net = model
    x = (a - mu) @ mat
    return np.stack(
        (np.linalg.norm(x, axis=1), net(torch.from_numpy(x)).numpy().ravel())
    )


def field(mask, values):
    f = np.zeros(mask.shape, "f")
    f[mask] = values
    return cv.blur(f, (3, 3))


def component(f, m, t):
    n, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(m & (f > t)))
    if n == 1:
        return np.zeros_like(m)
    return labels == 1 + stats[1:, 4].argmax()


@dataclass
class Limit:
    cut: float
    area: int

    @classmethod
    def learn(cls, m, fields):
        cut = float(np.percentile(np.stack([f[m] for f in fields]), 99.9))
        return cls(cut, max(int(component(f, m, cut).sum()) for f in fields))

    def check(self, m, f, multiple=1):
        patch = component(f, m, self.cut)
        return patch if patch.sum() > multiple * self.area else None


@dataclass
class Texture:
    names = ("tile_distance", "tile_neural", "tile_extra", "tile_confirmed")
    ref: object
    models: list
    limits: list

    @classmethod
    def learn(cls, ref, train, val, seed):
        if ref is None:
            return None
        rng = np.random.default_rng(seed)
        banks = [[] for m in ref.masks]
        for im in train:
            a = tiles(im)
            for b, m in zip(banks, ref.masks, strict=True):
                b.append(a[m][rng.integers(m.sum(), size=256)])
        models = [tilefit(np.concatenate(b), seed) for b in banks]
        maps = [
            [tilemap(model, a[m]) for model, m in zip(models, ref.masks, strict=True)]
            for a in map(tiles, val)
        ]
        limits = [
            [Limit.learn(m, [field(m, row[i][j]) for row in maps]) for j in (0, 1)]
            for i, m in enumerate(ref.masks)
        ]
        return cls(ref, models, limits)

    def options(self, im, prior):
        result = [prior] * len(self.names)
        occupied = prior.any()
        a = None
        for i, m in enumerate(self.ref.masks):
            if occupied:
                if not np.array_equal(prior, full(m, prior.shape)):
                    continue
                # A missing material may affect the entire region.
                if probabilities(self.ref.model, im)[interior(m), i].mean() < 0.5:
                    return result
            if a is None:
                a = tiles(im)
            scores = tilemap(self.models[i], a[m])
            if occupied:
                for j, limit in enumerate(self.limits[i]):
                    patch = limit.check(m, field(m, scores[j]))
                    if patch is not None:
                        result[j] = full(patch, prior.shape)
                result[2:] = [result[1]] * 2
                return result
            neural = field(m, scores[1])
            for j, multiple in enumerate((1, 2), start=2):
                patch = self.limits[i][1].check(m, neural, multiple)
                if patch is not None:
                    result[j] = result[j] | full(patch, prior.shape)
        return result
