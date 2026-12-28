"""Learn which pairs of split warnings are plausible on one discovered object."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_split import fields, mask


def pairs(c, p, centers):
    s = c * np.sqrt(p)
    a = cv.dilate(s, np.ones((23, 23), "B"))
    x, y = np.nonzero((s == a) & (s > 0))
    top = np.argsort(s[x, y])[-32:]
    pts = np.column_stack([x[top], y[top]])
    i, j = np.triu_indices(len(pts), 1)
    edges = np.stack((pts[i], pts[j]), 1)
    if not len(edges) or not len(centers):
        return edges[:0], np.empty((0, 5), "f"), np.empty(0, "f")
    l, m = np.linspace(pts[i], pts[j], 16).round().astype(int).transpose(2, 0, 1)
    path = c[l, m]
    prob = p[l, m]
    d = np.linalg.norm(edges[:, :, None, :] - centers, axis=-1)
    radius = d.max(1).min(1)
    feats = np.column_stack(
        [
            np.linalg.norm(pts[i] - pts[j], axis=1),
            path.min(0),
            path.mean(0),
            radius,
            np.sqrt(prob[[0, -1]].min(0)),
        ]
    )
    return (
        edges,
        feats.astype("f"),
        np.minimum(s[x[top[i]], y[top[i]]], s[x[top[j]], y[top[j]]]),
    )


def sample(im, crowd, split):
    pts, scores = crowd.detector.locate(im)
    c, p = fields(im, split.region, split.net)
    return p, pairs(c, p, pts[scores > crowd.limit, ::-1])


def fit(bank, seed, r):
    x = torch.from_numpy(np.vstack(bank))
    if len(x) < 2:
        return None
    mean = x[:, :4].mean(0)
    std = x[:, :4].std(0).clamp_min(0.01)
    pool = x[x[:, 3] <= r * 1.25]
    weights = pool[:, 0] ** 2 * pool[:, 1] ** 2
    if not weights.sum():
        return None
    hard = x[torch.topk(x[:, 4], max(1, len(x) // 50)).indices]
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.008)
        for _ in range(600):
            a = x[torch.randint(len(x), (512,))]
            a[:128] = hard[torch.randint(len(hard), (128,))]
            b = pool[torch.multinomial(weights, 512, replacement=True)]
            u, v = model((torch.cat([a, b])[:, :4] - mean) / std).chunk(2)
            loss = nn.functional.softplus(u).mean() + nn.functional.softplus(-v).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, std


@torch.no_grad()
def rank(params, row):
    edges, x, base = row
    if not len(edges):
        return [(0, None)] * 2
    model, m, std = params
    affinity = model((torch.from_numpy(x[:, :4]) - m) / std).flatten().sigmoid().numpy()
    return [(a.max(), edges[a.argmax()]) for a in (base, base * affinity)]


@dataclass
class Affinity:
    crowd: object
    split: object
    params: tuple
    limits: np.ndarray
    names = ("affinity_plain", "affinity_validation", "affinity_reserved")

    @classmethod
    def learn(cls, assort, split, train, val, seed):
        if assort is None or split is None or len(train) < 2 or not len(val):
            return None
        crowd = assort.crowd
        bank = [sample(im, crowd, split)[1][1] for im in train[::3]]
        params = fit(bank, seed, crowd.radius)
        if params is None:
            return None

        def limits(ims):
            return np.max(
                [
                    [score for score, _ in rank(params, sample(im, crowd, split)[1])]
                    for im in ims
                ],
                0,
            )

        a = limits(val)
        b = np.maximum(a, limits(train[1::3]))
        return cls(crowd, split, params, np.array([b[0], a[1], b[1]]))

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        p, row = sample(im, self.crowd, self.split)
        raw, neural = rank(self.params, row)
        return [
            mask(p, pts, self.split.scale, 0.1) if score > limit else prior
            for (score, pts), limit in zip(
                (raw, neural, neural), self.limits, strict=True
            )
        ]
