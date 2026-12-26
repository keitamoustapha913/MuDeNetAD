"""Estimate a normal silhouette from randomly occluded distance fields."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .local_depth import LocalDepth
from .outline_distance import OutlineDistance, border, distance, gray, reduce_field


def stability(train):
    sample = train[:: max(1, len(train) // 24)]
    images = [gray(im) for im in sample]
    threshold = float(np.quantile(np.concatenate([border(im) for im in images]), 0.997))
    mean = np.mean([reduce_field(im > threshold) for im in images], axis=0)
    coverage = float(mean.mean())
    stable = float((mean > 0.95).mean() / max(coverage, 1e-6))
    return {"coverage": coverage, "stable": stable}


def eligible(stats):
    return 0.1 < stats["coverage"] < 0.95 and stats["stable"] > 0.9


def fit_fields(data, mean, basis, seed, steps=400):
    band = np.abs(mean) < 9
    x = torch.from_numpy(data[:, band] - mean[band])
    coeff = x @ torch.from_numpy(basis)
    scale = coeff.std(0).clamp_min(1)
    target = coeff / scale
    coords = torch.from_numpy(np.argwhere(band)).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.size(1), 32), nn.SiLU(), nn.Linear(32, target.size(1))
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for _ in range(steps):
            idx = torch.randint(len(x), (24,))
            centers = coords[torch.randint(len(coords), (24,))]
            radius = torch.rand(24, 1, 2) * min(mean.shape) * 0.18
            hidden = ((coords[None] - centers[:, None]).abs() < radius).all(2)
            observed = x[idx].clamp(-4, 4).masked_fill(hidden, 0)
            prediction = net(observed)
            loss = (prediction - target[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), scale.numpy()


@dataclass
class MaskedOutline:
    original: OutlineDistance
    net: nn.Module
    scale: np.ndarray

    @property
    def threshold(self):
        return self.original.threshold

    @torch.no_grad()
    def estimate(self, image):
        mean = self.original.mean
        band = abs(mean) < 9
        delta = distance(image, self.threshold)[band] - mean[band]
        coeff = self.net(torch.from_numpy(delta.clip(-4, 4))).numpy() * self.scale
        field = mean.copy()
        field[band] += self.original.basis @ coeff
        return cv.resize(field, image.shape[1::-1])


@dataclass
class OutlineInspector:
    models: dict
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        stats = stability(train)
        if not eligible(stats):
            return None
        original = OutlineDistance.learn(train, val)
        if original is None:
            return None
        data = np.stack([distance(im, original.threshold) for im in train])
        net, scale = fit_fields(data, original.mean, original.basis, seed)
        learned = MaskedOutline(original, net, scale)
        models = {
            name: LocalDepth.learn(model, train, val)
            for name, model in (("stat", original), ("learned", learned))
        }
        return cls(models, {**stats, **{name: m.limits for name, m in models.items()}})

    def masks(self, image):
        a, b = [self.models[name].masks(image) for name in ("stat", "learned")]
        result = {}
        for name in ("joint", "grow5", "grow9"):
            result["stat_" + name] = a[name]
            result["learned_" + name] = b[name]
            if (a[name] & b[name]).any():
                result["confirmed_" + name] = b[name]
        return result
