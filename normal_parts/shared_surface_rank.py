"""Learn to rank connected warnings from synthetic changes to healthy items."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_surface_swap as previous
from .shared_experts import groups


def candidates(z, ref):
    field = cv.blur(z, (3, 3))
    avg, std = ref
    scaled = cv.blur((z - avg) / std, (3, 3))
    n, labels, stats, centers = cv.connectedComponentsWithStats((field > 0).astype("B"))
    for i in range(1, n):
        mask = labels == i
        a = field[mask]
        b = scaled[mask]
        _, _, w, h, size = stats[i]
        x, y = centers[i]
        yield (
            mask,
            [
                a.sum(),
                a.mean(),
                a.max(),
                b.mean(),
                b.max(),
                np.log(size),
                size / (w * h),
                min(w, h) / max(w, h),
                np.hypot(x - (field.shape[1] - 1) / 2, y - (field.shape[0] - 1) / 2),
            ],
        )


@torch.random.fork_rng(devices=[])
def fit(negative, positive, seed):
    torch.manual_seed(seed)
    x = torch.tensor(negative + positive, dtype=torch.float32)
    y = torch.arange(len(x)) >= len(negative)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-4)
    x = (x - mean) / scale
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(200):
        loss = F.binary_cross_entropy_with_logits(
            net(x).flatten(),
            y.float(),
            pos_weight=torch.tensor(len(negative) / len(positive)),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(row):
        return net((torch.tensor(row, dtype=torch.float32) - mean) / scale).item()

    return score


def examples(net, bank, donors, seed):
    rng = np.random.default_rng(seed + 1)
    for role, crops in bank.items():
        pairs = [
            previous.exchange(im, donors[rng.integers(len(donors))], rng)
            for im in crops
            for _ in range(3)
        ]
        for i in range(0, len(pairs), 8):
            batch = pairs[i : i + 8]
            for z, (_, mask) in zip(
                previous.response(net, [(x,) for x, m in batch]), batch, strict=True
            ):
                yield role, z, mask[::2, ::2]


@dataclass
class Rank:
    swap: previous.Swap
    score: Callable[[list], float]
    limits: dict

    @classmethod
    def learn(cls, swap, images, valid, seed):
        bank, donors = previous.sample(images, swap.parts, seed)
        refs = swap.references
        healthy = []
        for role, crops in bank.items():
            for i in range(0, len(crops), 8):
                for z in previous.response(swap.net, [(x,) for x in crops[i : i + 8]]):
                    healthy.extend((role, d) for _, d in candidates(z, refs[role]))
        positive = [
            d
            for r, z, target in examples(swap.net, bank, donors, seed)
            for m, d in candidates(z, refs[r])
            if target[m].mean() > 0.25
        ]
        if not positive or not healthy:
            return None
        score = fit([d for r, d in healthy], positive, seed)
        for im in valid:
            for role, crops in groups(im, swap.parts):
                if role in refs:
                    for z in previous.response(swap.net, crops):
                        healthy.extend((role, d) for _, d in candidates(z, refs[role]))
        limits = {}
        for role, d in healthy:
            limits[role] = np.maximum(limits.get(role, -np.inf), [score(d), d[0]])
        return cls(swap, score, limits)

    def options(self, image, prior):
        masks = dict.fromkeys(
            ("prior", "rank", "mass", "both", "quarter", "half", "core"), prior
        )
        if prior.any():
            return masks
        for role, crops in groups(image, self.swap.parts):
            if role not in self.limits:
                continue
            for (x, y, s, _), z in zip(
                crops, previous.response(self.swap.net, crops), strict=True
            ):
                field = cv.blur(z, (3, 3))
                for mask, d in candidates(z, self.swap.references[role]):
                    rank, mass = np.array([self.score(d), d[0]]) > self.limits[role]
                    selected = {}
                    if rank:
                        selected["rank"] = mask
                    if mass:
                        selected["mass"] = mask
                    if rank and mass:
                        selected["both"] = mask
                        for name, fraction in (
                            ("quarter", 0.25),
                            ("half", 0.5),
                            ("core", 0.75),
                        ):
                            selected[name] = mask & (field > fraction * d[2])
                    for name, region in selected.items():
                        if masks[name] is prior:
                            masks[name] = prior.copy()
                        masks[name][y : y + s, x : x + s] |= (
                            cv.resize(region.astype("f"), (s, s)) > 0.5
                        )
        return masks


@dataclass
class Inspector:
    base: previous.Inspector
    rank: Rank | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        rank = Rank.learn(base.swap, images, valid, seed) if base.swap else None
        return cls(base, rank)

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.rank is None else self.rank.options(image, prior)["core"]
