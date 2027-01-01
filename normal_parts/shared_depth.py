"""Learn spatial support and outline confidence on healthy repeated components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_scars as scars
from .shared_portions import field


def samples(image, parts):
    return [c for part in parts for c in scars.cuts(image, part)]


def distances(images, parts):
    maps = []
    for im in images:
        depth = cv.resize(field(im), im.shape[1::-1])
        for a, b, side, _ in samples(im, parts):
            maps.append(cv.resize(depth[b : b + side, a : a + side], (40, 40)))
    return np.stack(maps) if maps else None


@torch.random.fork_rng(devices=[])
def support(maps, seed):
    """Fit typical depth as a smooth function of relative crop coordinates."""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    x = torch.linspace(-1, 1, 40)
    pts = torch.stack(torch.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    y = torch.tensor(maps.reshape(-1, 1600) / maps.max())
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(250):
        opt.zero_grad()
        pred = net(pts).flatten()
        loss = (pred - y[torch.randint(len(y), (12,))]).abs().mean()
        loss.backward()
        opt.step()
    return net(pts).detach().numpy().reshape(40, 40).clip(0)


def weights(depth):
    return np.minimum(1, depth / max(float(np.percentile(depth, 75)), 1e-6))


@torch.no_grad()
def scores(net, crops):
    """Align the four views before averaging, without a circular mask."""
    if not crops:
        return []
    x = scars.scarin([np.rot90(c[-1], k) for k in range(4) for c in crops])
    pred = net(x)[:, 0].sigmoid().numpy().reshape(4, len(crops), 40, 40)
    return [
        np.mean(
            [np.rot90(cv.GaussianBlur(row, (5, 5), 1), -k) for k, row in enumerate(ms)],
            0,
        )
        for ms in zip(*pred, strict=True)
    ]


def coverage(net, crops, seed):
    """Estimate a cutoff retaining 90 percent of simulated positive pixels."""
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, len(crops), 16):
        batch = [scars.edits(c[-1], rng) for c in crops[start : start + 16]]
        raw = scores(net, [(0, 0, 80, im) for im, _ in batch])
        vals.extend(s[m[::2, ::2] > 0] for s, (_, m) in zip(raw, batch, strict=True))
    return (
        float(np.percentile(np.concatenate(vals), 10))
        if any(v.size for v in vals)
        else None
    )


def outline(z, limit, low, side):
    if z.max() <= limit:
        return None
    g = cv.resize(z, (side, side))
    _, labels = cv.connectedComponents((g > low).astype("B"))
    selected = np.unique(labels[g > 0.98 * limit])
    return np.isin(labels, selected[selected != 0])


@dataclass
class Depth:
    model: scars.Scars
    profiles: dict
    limits: dict
    low: float

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None:
            return None
        maps = distances(images, model.parts)
        if maps is None or not np.isfinite(maps).all() or maps.max() <= 0:
            return None
        profiles = {
            "median": weights(np.median(maps, axis=0)),
            "network": weights(support(maps, seed)),
        }
        groups = [samples(im, model.parts) for im in valid]
        low = coverage(model.net, [c for group in groups for c in group], seed)
        if low is None or low <= 0:
            return None
        limits = {key: 0.0 for key in profiles}
        for group in groups:
            for z in scores(model.net, group):
                for key, w in profiles.items():
                    limits[key] = max(limits[key], float((z * w).max()))
        if min(limits.values()) <= 0:
            return None
        return cls(model, profiles, limits, low)

    def options(self, image, prior):
        result = dict.fromkeys(("median", "network", "calibrated", "complete"), prior)
        if prior.any():
            return result
        crops = samples(image, self.model.parts)
        for (a, b, side, _), z in zip(
            crops, scores(self.model.net, crops), strict=True
        ):
            for key in result:
                profile = "network" if key in ("network", "complete") else "median"
                limit = self.limits[profile]
                low = (
                    min(0.98 * limit, self.low)
                    if key in ("calibrated", "complete")
                    else 0.5 * limit
                )
                patch = outline(z * self.profiles[profile], limit, low, side)
                if patch is not None:
                    if result[key] is prior:
                        result[key] = prior.copy()
                    result[key][b : b + side, a : a + side] |= patch
        return result


@dataclass
class Inspector:
    base: scars.Inspector
    depth: Depth | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = scars.Inspector.learn(sources, images, valid, seed)
        return cls(base, Depth.learn(base.scars, images, valid, seed))

    def predict(self, image):
        if self.depth is None:
            return self.base.predict(image)
        return self.depth.options(image, self.base.base.predict(image))["complete"]
