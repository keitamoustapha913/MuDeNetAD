"""Recognize small marks by combining local color and contrast evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_relief as previous
from . import spot_context as context
from .rim import segment
from .shared_experts import groups


def candidates(image, items, *, reduced=False):
    for role, crops in items:
        for x, y, w, small in crops:
            source = small if reduced else image[y : y + w, x : x + w]
            patch = cv.resize(source, (128, 128), interpolation=cv.INTER_AREA)
            for point in context.peaks(patch):
                center = np.rint(
                    np.array([x, y]) + (point[:2] + 0.5) * w / 128 - 0.5
                ).astype(int)
                yield (
                    context.patch(patch, point),
                    role,
                    center,
                    max(1, round(w * 20 / 128)),
                )


def margins(values, roles, models, limits):
    result = {}
    for mode, model in models.items():
        scores = context.score(model, values, mode)
        result[mode] = scores - np.array([limits[mode][r] for r in roles])
    result["joint"] = result["raw"] + result["ratio"]
    return result


@dataclass
class Spot:
    parts: list
    models: dict
    limits: dict
    reduced: bool

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, parts, images, valid, seed, *, reduced=False):
        if not parts:
            return None

        def collect(bank):
            return [
                (patch, r)
                for im in bank
                for patch, r, _, _ in candidates(im, groups(im, parts), reduced=reduced)
            ]

        samples = collect(images)
        n = len(samples)
        if not n:
            return None
        known = {r for _, r in samples}
        samples.extend((a, r) for a, r in collect(valid) if r in known)
        patches, roles = zip(*samples, strict=True)
        a = np.stack(patches)
        values = context.rings(a)
        edited = context.rings(context.synthesize(a[:n], seed))
        models = {}
        limits = {}
        for mode in ("raw", "ratio"):
            net = context.fit(values[:n], edited, mode, seed)
            logits = context.score(net, values, mode)
            models[mode] = net
            limits[mode] = {
                r: max(z for z, k in zip(logits, roles, strict=True) if k == r)
                for r in known
            }
        return cls(parts, models, limits, reduced)

    def proposals(self, image):
        out = {}
        found = [
            c
            for c in candidates(image, groups(image, self.parts), reduced=self.reduced)
            if c[1] in self.limits["raw"]
        ]
        if not found:
            return out
        patches, roles, centers, sizes = zip(*found, strict=True)
        values = context.rings(np.stack(patches))
        for mode, z in margins(values, roles, self.models, self.limits).items():
            i = z.argmax()
            if z[i] > 0:
                out[mode] = centers[i], sizes[i]
        return out

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "raw", "ratio", "joint"), prior)
        if not prior.any():
            for mode, (center, size) in self.proposals(image).items():
                out[mode] = segment(image, center, size)[1]
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    spot: Spot | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        parts = base.surface.parts if base.surface is not None else []
        return cls(base, Spot.learn(parts, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.spot is None else self.spot.options(image, prior)["joint"]
