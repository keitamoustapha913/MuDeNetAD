"""Recognize two-material transitions from normal patch predictions."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .material_interface import MaterialInterface


def examples(profiles, split, count):
    """Stretch both sides or mirror just one side, including its edge artifacts."""
    size = profiles.size(2)
    rows = profiles[torch.randint(len(profiles), (count,))]
    cuts = torch.randint(1, size, (count, 1))
    x = torch.arange(size)[None, :] + 0.5
    source = torch.where(
        x < cuts,
        x * split / cuts,
        split + (x - cuts) * (size - split) / (size - cuts),
    )
    pivot = torch.randint(1, size, (count, 1)) / size
    depth = torch.minimum(x / size / pivot, (1 - x / size) / (1 - pivot))
    single = torch.where(
        torch.rand(count, 1) > 0.5, depth * split, size - depth * (size - split)
    )
    source[count // 2 :] = single[count // 2 :]
    indices = source.long().clamp(0, size - 1)[:, None].expand(-1, 2, -1)
    return rows.gather(2, indices), (torch.arange(count) < count // 2).float()


def fit(profiles, split, seed, steps):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(profiles.size(2) * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            batch, labels = examples(profiles, split, 64)
            loss = F.binary_cross_entropy_with_logits(net(batch).flatten(), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@dataclass
class InterfaceProfile:
    geometry: MaterialInterface
    bins: np.ndarray
    expected: np.ndarray
    net: nn.Module
    limit: float

    @staticmethod
    def profile(probability, support, bins):
        values = probability[support]
        sums = np.stack([np.bincount(bins, weights=v) for v in values.T])
        return torch.tensor(sums / np.bincount(bins), dtype=torch.float32)

    @classmethod
    def learn(cls, group, train, validation, seed, *, steps=500):
        geometry = MaterialInterface.learn(group, validation)
        if geometry is None:
            return None
        levels, bins = np.unique(geometry.levels, return_inverse=True)
        split = int((levels < 0).sum())
        if min(split, len(levels) - split) < 2:
            return None

        def profiles(fields):
            return torch.stack([cls.profile(p, geometry.support, bins) for p in fields])

        net = fit(profiles(train), split, seed, steps)
        with torch.no_grad():
            # Retain half the smallest clean margin above the binary decision.
            limit = max(0.0, float(net(profiles(validation)).min()) * 0.5)
        return cls(geometry, bins, np.mean(validation, axis=0), net, limit)

    @torch.no_grad()
    def predict(self, probability):
        geometry = self.geometry
        profile = self.profile(probability, geometry.support, self.bins)
        if float(self.net(profile[None]).item()) < self.limit:
            return None
        cut, _ = geometry.measure(probability)
        bound = np.clip(cut, geometry.low, geometry.high)
        if cut == bound:
            return None
        mask = np.zeros_like(geometry.support)
        mask[geometry.support] = (geometry.levels < cut) != (geometry.levels < bound)
        if not mask.any():
            return None
        # Evidence for the expanding material where its neighbor normally occurs.
        growing = int(cut < bound)
        evidence = probability[:, :, growing] * self.expected[:, :, 1 - growing]
        return mask, evidence * geometry.support

    def report(self):
        return {
            "low": self.geometry.low,
            "high": self.geometry.high,
            "limit": self.limit,
        }


def resize_ranked(score, shape, evidence):
    """Keep the original mask decision even at interpolated edges."""
    import cv2 as cv

    from localization_metrics import BIN

    from .shared_inventory import rank_refinement

    result = cv.resize(score, shape[::-1])
    if evidence:
        mask = np.rint(result * 255) >= BIN
        for support, field in evidence:
            active = cv.resize(support.astype("f"), shape[::-1]) > 0
            ranks = rank_refinement(mask, cv.resize(field, shape[::-1]))
            result[active] = ranks[active]
    return result
