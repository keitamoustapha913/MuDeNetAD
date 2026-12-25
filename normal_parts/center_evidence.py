"""Estimate support for a missing role from local evidence and normal center offsets."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .crop_evidence import registered_sample
from .landmark_targets import correspondence
from .set_completion import hide_one


def center_targets(vacancy, rows):
    """Match the 16 by 16 sampling grid, including its half-pixel origin."""
    ordered = correspondence(rows[:, :-1, :2])
    expected = vacancy.completion.predict(hide_one(ordered)[0]).reshape(ordered.shape)
    return grid_targets(vacancy.coords, ordered - expected)


def grid_targets(coords, offsets):
    """The footprint samples are two pixels apart and downsampled to 16 cells."""
    delta = offsets.reshape(-1, 2)
    return (delta - coords[0, 0] + 1) * 8 / np.array(coords.shape[1::-1]) - 0.5


def density(points):
    grid = torch.arange(16)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    delta = torch.stack([x, y], -1) - torch.FloatTensor(points)[:, None, None]
    return (-0.5 * delta.square().sum(-1)).flatten(1).softmax(1).reshape(-1, 1, 16, 16)


@dataclass
class CenterEvidence:
    net: nn.Module
    prior: torch.Tensor
    expectation: float

    @classmethod
    def fit(cls, samples, points, count, seed, *, steps=400):
        if (
            count < 2
            or not len(samples)
            or len(samples) % count
            or samples.shape != (len(samples), 2, 16, 16)
            or points.shape != (len(samples), 2)
            or not np.isfinite(points).all()
        ):
            raise ValueError(
                "Expected complete ordered sets of normal windows and centers"
            )
        values = torch.tensor(samples[:, :1], dtype=torch.float32) / 255
        target = density(points)
        prior = target.reshape(-1, count, 1, 16, 16).mean(0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 3, padding=1)
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(steps):
                ids = torch.randint(len(values), (32,))
                logits = net(values[ids])
                # Contrast this image's actual center with a center sampled
                # independently from the same role across normal images.
                loss = (
                    F.softplus(-logits) * target[ids]
                    + F.softplus(logits) * prior[ids % count]
                ).sum() / len(ids)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                normal = torch.cat([net(v).exp() for v in values.split(128)])
                expectation = float((normal * prior.mean(0)).sum() / len(normal))
        return cls(net, prior, expectation)

    @torch.no_grad()
    def scores(self, sample, role):
        if not 0 <= role < len(self.prior):
            raise ValueError("Unknown spatial role")
        field, visible = torch.tensor(sample, dtype=torch.float32) / 255
        response = self.net(field[None, None])[0].exp()
        evidence = response * visible
        unseen = 1 - visible
        prior = self.prior[role]
        return {
            "spatial": float(((evidence + self.expectation * unseen) * prior).sum()),
            "neutral": float(((evidence + unseen) * prior).sum()),
            "zero": float((evidence * prior).sum()),
            "pooled": float(
                ((evidence + self.expectation * unseen) * self.prior.mean(0)).sum()
            ),
        }

    def observe(self, model, image, row):
        center, role = model.registered(image, row)
        return self.scores(registered_sample(model, image, center), role)


@dataclass
class CenterVacancy:
    model: object
    evidence: CenterEvidence
    limits: dict

    @classmethod
    def calibrate(cls, model, evidence, validation, held):
        limits = {}
        for image, row in zip(validation, held, strict=True):
            for name, value in evidence.observe(model, image, row).items():
                limits[name] = min(limits.get(name, np.inf), value)
        if not limits:
            raise ValueError("Need normal validation images")
        return cls(model, evidence, limits)

    def predict(self, image, row):
        if not self.model.candidate(row):
            return None
        first = self.model.predict(image, row)
        if first is not None:
            return first
        center, role = self.model.registered(image, row)
        scores = self.evidence.scores(
            registered_sample(self.model, image, center), role
        )
        if scores["spatial"] >= self.limits["spatial"]:
            return None
        vacancy = self.model.vacancy
        return vacancy.project(image.shape[:2], center, vacancy.masks[role])
