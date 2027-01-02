"""Recognize narrow surface damage from simulated curved cuts on healthy items."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from torch import nn

from . import shared_landmark_filter as previous
from . import shared_surface_swap as surface
from .shared_experts import groups
from .shared_inner_landmark import collect


def slit(im, _donor, rng):
    y, x = rng.integers(10, 70, 2)
    theta = rng.uniform(0, np.pi)
    dy, dx = np.ogrid[-y : 80 - y, -x : 80 - x]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = dy * np.cos(theta) - dx * np.sin(theta)
    a, b = rng.uniform(6, 23), rng.uniform(1, 5)
    noise = cv.resize(rng.standard_normal((18, 18)).astype("f"), (80, 80))
    v = v + rng.uniform(-3, 3) * (u / a) ** 2 + noise * rng.uniform(0, 0.65)
    rad = abs(u / a) ** 2 + abs(v / b)
    m = rad < 1
    alpha = cv.GaussianBlur(m.astype("f"), (0, 0), rng.uniform(0.4, 0.8))[..., None]
    ref = cv.GaussianBlur(im.astype("f"), (0, 0), 2)
    shift = rng.normal(0, 7, 3) + rng.uniform(-30, 25)
    shade = np.clip(1 - rad, 0, 1) * rng.uniform(-90, 30) + np.clip(
        v / b, -1, 1
    ) * rng.uniform(-60, 60)
    value = ref + shift + (noise * 4 + shade)[..., None]
    return np.clip(im * (1 - alpha) + alpha * value, 0, 255).astype("B"), m


def scores(net, crops):
    return np.concatenate(
        [
            surface.response(net, [(0, 0, 80, c) for c in crops[start : start + 10]])
            for start in range(0, len(crops), 10)
        ]
    )


@dataclass
class Calibration:
    mean: dict
    local: dict
    residual: dict
    peak: float

    @classmethod
    def learn(cls, training, validation):
        mean = {r: z.mean(0) for r, z in training.items()}
        local = {}
        residual = {}
        for r, z in training.items():
            healthy = np.concatenate([z, validation[r]]) if r in validation else z
            local[r] = float(healthy.max())
            residual[r] = float((healthy - mean[r]).max())
        return cls(mean, local, residual, max(local.values()))

    def triggers(self, role, z):
        global_peak = z > self.peak
        relative = z - self.mean[role] > self.residual[role]
        return {
            "local": z > self.local[role],
            "global": global_peak,
            "relative": relative,
            "joint": global_peak & relative,
        }


@dataclass
class Fissure:
    parts: list
    net: nn.Module
    calibration: Calibration

    @classmethod
    def learn(cls, images, valid, seed):
        regions = surface.select(images, surface.Blends.learn(images, valid, seed))
        parts = surface.Portions.learn(regions, images, valid, seed)
        if not parts:
            return None
        bank = collect(images, parts)
        crops = [c for row in bank.values() for c in row]
        if not crops:
            return None
        net = surface.train(crops, crops, seed, steps=800, edit=slit)
        train = {r: scores(net, row) for r, row in bank.items()}
        val = {
            r: scores(net, row) for r, row in collect(valid, parts).items() if r in bank
        }
        return cls(parts, net, Calibration.learn(train, val))

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "local", "global", "relative", "joint"), prior)
        if prior.any():
            return out
        for role, crops in groups(image, self.parts):
            if role not in self.calibration.mean:
                continue
            for (x, y, w, _), z in zip(
                crops, surface.response(self.net, crops), strict=True
            ):
                for key, trigger in self.calibration.triggers(role, z).items():
                    patch = surface.outline(z, trigger, w)
                    if patch is not None:
                        if out[key] is prior:
                            out[key] = prior.copy()
                        out[key][y : y + w, x : x + w] |= patch
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    check: Fissure | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Fissure.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
