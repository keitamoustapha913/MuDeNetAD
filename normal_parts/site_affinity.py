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


def sample(im, crowd, split, distances=None):
    pts, scores = crowd.detector.locate(im)
    c, p = fields(im, split.region, split.net)
    centers = pts[scores > crowd.limit, ::-1]
    row = pairs(c, p, centers)
    if distances is not None and len(row[0]):
        distances.append(
            np.linalg.norm(row[0][:, :, None] - centers, axis=-1).astype("f")
        )
    return p, row


def ownership(distances, *, hard=False):
    """Estimate shared membership from distances to the learned centers."""
    if not distances:
        return torch.empty(0)
    width = max(d.shape[-1] for d in distances)
    # Different images may have different numbers of visible centers.
    padded = [
        np.pad(d, ((0, 0), (0, 0), (0, width - d.shape[-1])), constant_values=np.inf)
        for d in distances
    ]
    d = torch.from_numpy(np.vstack(padded))
    if hard:
        nearest = d.argmin(-1)
        return (nearest[:, 0] == nearest[:, 1]).float()
    # Estimate twice the coordinate variance from radial squared distances.
    spread = d.min(-1).values.square().mean().clamp_min(1e-6)
    membership = (-d.square() / spread).softmax(-1)
    return (membership[:, 0] * membership[:, 1]).sum(-1)


def fit(bank, seed, r, membership=None):
    x = torch.from_numpy(np.vstack(bank))
    if len(x) < 2:
        return None
    mean = x[:, :4].mean(0)
    std = x[:, :4].std(0).clamp_min(0.01)
    pool = x[x[:, 3] <= r * 1.25] if membership is None else x
    weights = pool[:, 0] ** 2
    if membership is not None:
        weights = membership * weights
    weights = weights * pool[:, 1] ** 2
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

    ownership_names = ("ownership_plain", "ownership_validation", "ownership_reserved")

    @classmethod
    def learn(cls, assort, split, train, val, seed, *, soft=False):
        if assort is None or split is None or len(train) < 2 or not len(val):
            return None
        crowd = assort.crowd
        distances = [] if soft else None
        bank = [sample(im, crowd, split, distances)[1][1] for im in train[::3]]
        params = fit(bank, seed, crowd.radius, ownership(distances) if soft else None)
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
