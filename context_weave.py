"""Estimate unusual local relationships before assigning pixels to objects."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def observe(im, width=17):
    b, g, r = cv.split(im.astype("f"))
    y = (b + g + r) / 3
    dx = cv.Sobel(y, cv.CV_32F, 1, 0, ksize=3) / 8
    dy = cv.Sobel(y, cv.CV_32F, 0, 1, ksize=3) / 8

    def avg(a):
        return cv.blur(a, (width, width))[2::4, 2::4]

    def std(a):
        return np.sqrt(np.maximum(0, avg(a * a) - avg(a) ** 2))

    def corr(a, b):
        return (avg(a * b) - avg(a) * avg(b)) / (1 + std(a) * std(b))

    strength = dx * dx + dy * dy
    anisotropy = np.hypot(avg(dx * dx - dy * dy), 2 * avg(dx * dy)) / (
        1 + avg(strength)
    )
    sharp = np.abs(y - cv.blur(y, (3, 3)))
    cold = b - r
    green = g - (b + r) / 2
    return torch.from_numpy(
        np.stack(
            [
                avg(y),
                std(y),
                avg(cold),
                avg(green),
                std(cold),
                std(green),
                corr(cold, green),
                corr(y, cold),
                corr(y, green),
                avg(sharp),
                std(sharp),
                avg(np.sqrt(strength)),
                anisotropy,
                avg(sharp) / (1 + std(y)),
            ],
            -1,
        )
    )


@torch.random.fork_rng(devices=[])
def fit(bank, seed, steps=900):
    torch.manual_seed(seed)
    mean = bank.mean(0)
    scale = bank.std(0).clamp_min(0.01)
    x = (bank - mean) / scale
    d = x.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, d)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        sample = x[torch.randint(len(x), (512,))]
        corrupted = sample + torch.randn_like(sample) * 0.25
        loss = (net(corrupted) - sample).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, scale


@torch.no_grad()
def errors(m, view):
    net, mean, scale = m
    x = (view - mean) / scale
    return (net(x) - x).abs().numpy()


def maps(err):
    scores = [err.mean(-1), err.max(-1)]
    return np.stack([cv.blur(f, (n, n)) for f in scores for n in (3, 7, 13)])


def residual(models, im, width):
    view = observe(im, width)
    return np.mean([errors(m, view) for m in models], 0)


def crop(field, level, style):
    from context_density import select

    high = field.max()
    if high <= level:
        return np.zeros_like(field, dtype=bool)
    if style == "half":
        level = max(level, high / 2)
    if style == "third":
        level = max(level, high / 3)
    if style == "otsu":
        z = np.uint8(np.clip(field * 255 / high, 0, 255))
        level = max(level, cv.threshold(z, 0, 255, cv.THRESH_OTSU)[0] * high / 255)
    return select(field, (level + high) / 2, level)


class Weave:
    def __init__(self, width, models, limits, floors):
        self.width = width
        self.models = models
        self.limits = limits
        self.floors = floors

    @classmethod
    def learn(cls, train, valid, width=17, seeds=(42, 7)):
        bank = torch.cat([observe(im, width).reshape(-1, 14)[::31] for im in train])
        models = [fit(bank, s) for s in seeds]
        fields = []
        floors = []
        for im in valid:
            e = residual(models, im, width)
            fields.append(maps(e).max((1, 2)))
            floors.append(np.stack([e.mean(-1), e.max(-1)]))
        return cls(
            width, models, np.max(fields, 0), np.quantile(floors, 0.995, axis=(0, 2, 3))
        )

    def options(self, im):
        from context_density import project

        e = residual(self.models, im, self.width)
        ratios = maps(e).max((1, 2)) / np.maximum(self.limits, 1e-8)
        masks = {}
        if ratios.max() > 1:
            for name, f, level in zip(
                ("mean", "max"), [e.mean(-1), e.max(-1)], self.floors, strict=True
            ):
                for style in ("full", "half", "third", "otsu"):
                    masks[name + "_" + style] = project(
                        crop(f, level, style), im.shape[:2]
                    )
        return ratios, masks


class WeaveReview:
    def __init__(self, coarse, fine):
        self.coarse = coarse
        self.fine = fine

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7), width=5):
        return cls(
            Weave.learn(train, valid, 17, seeds),
            Weave.learn(train, valid, width, seeds),
        )

    def propose(self, im):
        from context_density import project

        ratios, _ = self.coarse.options(im)
        if ratios.min() <= 1:
            return {}
        e = residual(self.fine.models, im, self.fine.width)
        f = e.mean(-1)
        return {
            s: project(crop(f, self.fine.floors[0], s), im.shape[:2])
            for s in ("full", "third", "otsu")
        }


class ConfirmedReview:
    """Require a second coarse fit to confirm the photo before redrawing it."""

    def __init__(self, review, witness):
        self.review = review
        self.witness = witness

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7), confirmation=(13, 29)):
        if set(seeds) & set(confirmation):
            raise ValueError("Confirmation needs separate seeds")
        return cls(
            WeaveReview.learn(train, valid, seeds),
            Weave.learn(train, valid, 17, confirmation),
        )

    def refine(self, im, prior):
        proposal = self.review.propose(im).get("full")
        if proposal is None or not proposal.any():
            return prior
        ratios, _ = self.witness.options(im)
        return proposal if ratios.min() > 1 else prior
