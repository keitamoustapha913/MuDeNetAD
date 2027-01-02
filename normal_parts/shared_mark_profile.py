"""Learn whether the contrast across multiple windows resembles a surface pit."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_experts import groups
from .shared_surface_pit import Review as Pits
from .shared_surface_pit import locate, patch_at, project, run, samples, scores

MODES = ("prior", "network", "contrast", "local", "joint")


def row(c):
    return samples(patch_at(c, locate(c)))


def edit(c, u, rng):
    y, x = np.ogrid[:80, :80]
    theta = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(0, 23)
    dy = y - 40 - r * np.cos(theta)
    dx = x - 40 - r * np.sin(theta)
    a, b = rng.uniform(4, 14, 2)
    noise = cv.resize(rng.standard_normal((15, 15)).astype("f"), (80, 80))
    d = np.hypot(dy / a, dx / b)
    alpha = cv.blur((d + 0.12 * noise < 1).astype("f"), (5, 5))
    core = np.exp(-(dx**2 + dy**2) / rng.uniform(4, 28))
    mask = (rng.uniform(0.1, 0.45) + core * 0.75 + 0.1 * noise) * alpha
    shadow = (
        c * rng.uniform(0.12, 0.35) + u * rng.uniform(8, 30) + rng.normal(0, 3, 3)
    ) * mask[:, :, None]
    im = np.clip(c - shadow, 0, 255).astype("B")
    return im, core[locate(im)] > 0.25


def features(sample, axis):
    ring, centers = sample
    colors = ring @ axis
    return np.r_[
        scores(sample, axis),
        centers @ axis,
        np.percentile(colors, [10, 50, 90]),
        colors.std(),
    ]


@dataclass
class Profile:
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    limit: float
    positives: int

    @torch.no_grad()
    def predict(self, x):
        return (
            self.net((torch.tensor(x, dtype=torch.float32) - self.mean) / self.scale)
            .numpy()
            .ravel()
        )

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, crops, valid, axis, seed):
        rng = np.random.default_rng(seed)
        healthy = np.stack([features(row(c), axis) for c in crops + valid])
        fake = [
            features(row(im), axis)
            for _ in range(8)
            for c in crops
            for im, visible in [edit(c, axis, rng)]
            if visible
        ]
        if not fake:
            return None
        x = np.vstack([healthy[: len(crops)], fake])
        y = np.r_[np.zeros(len(crops)), np.ones(len(fake))]
        torch.manual_seed(seed)
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        mu = x.mean(0)
        sd = x.std(0).clamp_min(0.01)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 24),
            nn.SiLU(),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(250):
            out = net((x - mu) / sd).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model = cls(net.eval(), mu, sd, 0.0, len(fake))
        model.limit = float(model.predict(healthy).max())
        return model


def connected(crop, point, axis):
    """Follow a local dip beyond the square neural patch, including narrow cuts."""
    value = cv.GaussianBlur(crop @ axis, (0, 0), 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    depth = cv.morphologyEx(value, cv.MORPH_BLACKHAT, kernel)
    j, i = point
    peak = depth[j - 2 : j + 3, i - 2 : i + 3].max()
    y, x = np.ogrid[-40:40, -40:40]
    region = (depth > 0.3 * peak) & (y * y + x * x < 36**2)
    if not region[j, i]:
        return np.zeros_like(region)
    _, labels = cv.connectedComponents(region.astype("B"))
    return cv.dilate((labels == labels[j, i]).astype("B"), np.ones((5, 5), "B")) > 0


def decisions(sample, axis, limits, model):
    values = features(sample, axis)
    above = values[:4] > limits
    positive = model.predict(values)[0] > model.limit
    stable = values[-1] > sample[0][:, axis.argmin()].std() and np.all(values[:4] > 0)
    return above.all(), positive and above.any(), stable and above.any()


@dataclass
class Review:
    parts: list
    models: dict
    profiles: dict

    @classmethod
    def learn(cls, images, valid, seed, parts=None):
        from .shared_surface_shading import collect

        pits = Pits.learn(images, valid, seed, parts)
        if pits is None:
            return None
        train = collect(images, pits.parts)
        held = collect(valid, pits.parts)
        profiles = {
            role: Profile.learn(train[role], held[role], model.axis, seed)
            for role, model in pits.models.items()
        }
        return cls(pits.parts, pits.models, profiles)

    def options(self, image, prior):
        if prior.any():
            return dict.fromkeys(MODES, prior)
        out = {name: prior.copy() for name in MODES}
        for role, crops in groups(image, self.parts):
            if role not in self.models:
                continue
            surface = self.models[role]
            model = self.profiles[role]
            for x, y, side, crop in crops:
                if model is None:
                    out["prior"][y : y + side, x : x + side] |= surface.masks(
                        crop, side
                    ).get("joint", False)
                    continue
                point = locate(crop)
                patch = patch_at(crop, point)
                old, neural, contrast = decisions(
                    samples(patch), surface.axis, surface.limits, model
                )
                if not (old or neural or contrast):
                    continue
                learned = project(
                    run(surface.net, patch, surface.axis) > 0, point, side
                )
                trace = (
                    cv.resize(
                        connected(crop, point, surface.axis).astype("B"), (side, side)
                    )
                    > 0
                )
                mask = learned if old or not trace.any() else trace
                for name, active in [
                    ("prior", old),
                    ("network", neural),
                    ("contrast", contrast),
                    ("local", neural and contrast),
                    ("joint", neural and contrast),
                ]:
                    if active:
                        out[name][y : y + side, x : x + side] |= (
                            learned if name == "local" else mask
                        )
        for name in MODES:
            out[name] |= out["prior"]
        return out


@dataclass
class Inspector:
    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
