"""Find unusual surface patches with opposing color gradients on repeated items."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_experts import groups
from .shared_surface_shading import collect, parts_for


def interior(side, fraction):
    y, x = np.ogrid[:side, :side]
    return np.hypot(y - side / 2, x - side / 2) < fraction * side


def features(image):
    x = image.astype("f")
    region = interior(len(image), 0.375)
    fields = []
    for s in (3, 7, 13, 23, 37):
        mean = cv.blur(x, (s, s))
        std = np.maximum(cv.blur(x * x, (s, s)) - mean * mean, 0) ** 0.5
        fields.append(np.dstack((mean, std))[region])
    return np.stack(fields, 1)


def descriptor(x):
    return torch.cat([x.flatten(1), x.diff(dim=1).flatten(1)], 1)


@dataclass
class Context:
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def learn(cls, crops, seed):
        x = torch.tensor(np.concatenate([features(c) for c in crops]))
        a = descriptor(x)
        mean = a.mean(0)
        scale = a.std(0).clamp_min(0.1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(a.shape[1], 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(500):
                healthy = x[torch.randint(len(x), (512,))]
                cut = torch.randint(1, 5, (512, 1))
                swapped = torch.where(
                    (torch.arange(5) < cut)[:, :, None], healthy.flip(0), healthy
                )
                batch = descriptor(torch.cat([healthy, swapped]))
                logits = net((batch - mean) / scale).view(2, -1)
                loss = nn.functional.softplus(
                    torch.stack([logits[0], -logits[1]])
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), mean, scale)

    @torch.no_grad()
    def response(self, crop):
        x = descriptor(torch.from_numpy(features(crop)))
        score = self.net((x - self.mean) / self.scale).flatten().relu()
        field = np.zeros(crop.shape[:2], "f")
        field[interior(len(crop), 0.375)] = score.numpy()
        return cv.blur(field, (19, 19))


def opposing(crop):
    """Measure red and green edges going in opposite directions."""
    field = np.zeros(crop.shape[:2], "f")
    for sigma in (1, 2):
        smooth = cv.GaussianBlur(crop.astype("f"), (0, 0), sigma)
        dy, dx = np.gradient(smooth, axis=(0, 1))
        dot = dy[:, :, 1] * dy[:, :, 2] + dx[:, :, 1] * dx[:, :, 2]
        field += np.sqrt(np.maximum(-dot, 0))
    return cv.blur(field * interior(len(crop), 0.375), (9, 9))


def segment(crop, weights):
    """Choose the minority color component with the most supporting evidence."""
    side = len(crop)
    region = interior(side, 7 / 16)
    contrast = cv.GaussianBlur(crop[:, :, 2].astype("f") - crop[:, :, 1], (5, 5), 1)
    v = cv.normalize(contrast, None, 0, 255, cv.NORM_MINMAX).astype("B")
    threshold = cv.threshold(v[region], 0, 255, cv.THRESH_OTSU)[0]
    low = v <= threshold
    minority = low if low[region].mean() <= 0.5 else ~low
    count, labels = cv.connectedComponents((minority & region).astype("B"))
    if count < 2:
        return np.zeros_like(region)
    support = cv.resize(weights, (side, side))
    mass = np.bincount(labels.ravel(), weights=support.ravel())[1:]
    return labels == 1 + mass.argmax() if mass.max() > 0 else np.zeros_like(region)


@dataclass
class Review:
    parts: list
    models: dict
    limits: dict

    @classmethod
    def learn(cls, images, valid, seed):
        images, valid = np.stack(images), np.stack(valid)
        parts = parts_for(images, valid, seed)
        if not parts:
            return None
        train = collect(images, parts)
        held = collect(valid, parts)
        models = {}
        limits = {}
        for role, crops in train.items():
            if role not in held:
                continue
            model = Context.learn(crops, seed)
            peaks = [
                (model.response(c).max(), opposing(c).max()) for c in crops + held[role]
            ]
            limit = np.max(peaks, 0)
            if np.all(limit > 0):
                models[role] = model
                limits[role] = limit
        return cls(parts, models, limits) if models else None

    def options(self, image, prior):
        out = {k: prior.copy() for k in ("context", "opposing", "joint")}
        for role, crops in groups(image, self.parts):
            if role not in self.models:
                continue
            for x, y, side, crop in crops:
                a = self.models[role].response(crop)
                b = opposing(crop)
                strong, edge = np.array([a.max(), b.max()]) > self.limits[role]
                if not (strong or edge):
                    continue
                patch = image[y : y + side, x : x + side]
                for name, active, weights in [
                    ("context", strong, a),
                    ("opposing", edge, b),
                    (
                        "joint",
                        strong and edge,
                        a / max(a.max(), 1e-8) + b / max(b.max(), 1e-8),
                    ),
                ]:
                    if active:
                        out[name][y : y + side, x : x + side] |= segment(patch, weights)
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
