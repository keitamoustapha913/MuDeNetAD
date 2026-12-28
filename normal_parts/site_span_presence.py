"""Combine independent rankings of visible elongated parts using healthy pairs."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import extent_dense
from .site_span_count import rank, views


def evidence(counter, observations):
    _, pair = rank(counter.model, observations)
    raw = np.median(np.stack([record[0] for _, record in observations]), axis=0)
    # Each rank describes an inventory count, not the identity of one candidate.
    return np.stack([raw[1:3], pair[::-1]], axis=1)


@dataclass
class Presence:
    net: nn.Module
    center: np.ndarray
    scale: np.ndarray
    absent: float

    @classmethod
    def learn(cls, images, span, counter, seed):
        pairs = np.stack([evidence(counter, list(views(im, span))) for im in images])
        return cls.fit(pairs, seed)

    @classmethod
    def fit(cls, pairs, seed):
        center = pairs.mean((0, 1))
        scale = pairs.std((0, 1)).clip(0.001)
        data = torch.tensor((pairs - center) / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.025)
            for _ in range(120):
                logits = net(data).squeeze(2)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.tensor([1.0, 0.0]).expand_as(logits)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                scores = net(data).squeeze(2).numpy()
        threshold = min(float(scores[:, 0].min()), float(np.median(scores[:, 1])))
        return cls(net.eval(), center, scale, threshold)

    @torch.no_grad()
    def review(self, image, inventory, broad, previous, *, observations=None):
        span = inventory.span
        if observations is None:
            observations = list(views(image, span))
        x = evidence(inventory.counter, observations)[0]
        score = self.net(
            torch.tensor((x - self.center) / self.scale, dtype=torch.float32)
        ).item()
        if score < self.absent and not broad:
            return inventory.space.predict(image)[1]
        if not broad or score <= 0:
            return previous
        expected, tolerance, _ = span.limits
        local = np.zeros_like(previous)
        for k, (_, record) in enumerate(observations):
            distances = abs(record[1][:2, None] - expected)
            if distances.min(axis=1).max() <= tolerance:
                return previous
            mask = extent_dense.outline(
                np.rot90(previous, k).shape,
                record,
                span.limits,
                span.dense[-1],
                extra=False,
            )
            local |= np.rot90(mask, -k)
        return local if local.any() else previous
