"""Learn directional material displacement from normal compartment profiles."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .interface_profile import InterfaceProfile, examples


@torch.no_grad()
def margins(net, profiles):
    """For each direction require a win over both alternatives."""
    scores = net(profiles).numpy()
    return np.stack(
        [scores[:, i] - scores[:, [0, 3 - i]].max(1) for i in (1, 2)], axis=1
    )


def fit(train, validation, split, seed, steps=500):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(train.size(2) * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        center = train.mean((0, 2))
        for _ in range(steps):
            altered, _ = examples(train, split, 64)
            normal = train[torch.randint(len(train), (32,))]
            growing = (altered.mean(2) - center).argmax(1) + 1
            scores = net(torch.cat([normal, altered]))
            loss = F.cross_entropy(
                scores, torch.cat([torch.zeros(32, dtype=torch.long), growing])
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        synthetic, _ = examples(train, split, 4096)
    net.eval()
    floor = margins(net, torch.cat([train, validation])).max(0).clip(0)
    # Reserve a margin between the strongest normal response and a typical
    # positive response. Never let a weak synthetic direction lower the floor.
    typical = np.array(
        [
            np.median(v[v > 0]) if (v > 0).any() else np.inf
            for v in margins(net, synthetic).T
        ]
    )
    if not np.isfinite(typical).all():
        return None
    return net, np.maximum(floor, (floor + typical) / 2)


@dataclass
class Displacement:
    profile: InterfaceProfile
    net: nn.Module
    limit: np.ndarray
    confidence: np.ndarray

    @classmethod
    def learn(cls, group, train, validation, seed):
        train = list(train)
        if not train:
            return None
        profile = InterfaceProfile.learn(group, train, validation, seed)
        if profile is None:
            return None
        geometry = profile.geometry
        split = int((np.unique(geometry.levels) < 0).sum())

        def pack(rows):
            return torch.stack(
                [profile.profile(p, geometry.support, profile.bins) for p in rows]
            )

        result = fit(pack(train), pack(validation), split, seed)
        if result is None:
            return None
        confidence = np.max(
            [[p[m, j].mean() for j, m in enumerate(group)] for p in validation], axis=0
        )
        return cls(profile, *result, confidence)

    def predict(self, probability):
        geometry = self.profile.geometry
        support = geometry.support
        row = self.profile.profile(probability, support, self.profile.bins)
        winners = np.flatnonzero(margins(self.net, row[None])[0] > self.limit)
        if not len(winners):
            return None
        growing = int(winners[0])
        cut, _ = geometry.measure(probability)
        if (cut < geometry.low and growing == 1) or (
            cut > geometry.high and growing == 0
        ):
            transition = self.profile.predict(probability)
            if transition is not None:
                return (*transition, "material_shift")

        # A complete replacement can leave no internal cut. Edge artifacts
        # can also suggest a spurious cut even at unusually high coverage.
        z = geometry.levels
        mask = np.zeros_like(support)
        if (
            cut <= z.min()
            or cut > z.max()
            or probability[support, growing].mean() > self.confidence[growing]
        ):
            mask[support] = z < geometry.low if growing else z >= geometry.high
            evidence = (
                probability[:, :, growing] * self.profile.expected[:, :, 1 - growing]
            )
            return mask, evidence * support, "material_replacement"

        # Ambiguous appearance change. Keep the existing broad mask.
        mask[support] = z < 0 if growing else z > 0
        mask = support & (
            cv.dilate(mask.astype("uint8"), np.ones((11, 11), "uint8")) > 0
        )
        return mask, None, "material_change"

    def report(self):
        return {
            "profile": self.profile.report(),
            "limit": self.limit.tolist(),
            "confidence": self.confidence.tolist(),
        }
