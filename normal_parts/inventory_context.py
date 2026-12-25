"""Predict vacancies jointly from visible material and coverage of each role."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .registered_structure import predict as erased
from .role_mass import measure, shift


class InventoryContext(nn.Module):
    def __init__(self, context=True):
        super().__init__()
        self.context = context
        self.body = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        features = self.body(x)
        shared = (
            features.mean(1, keepdim=True).expand_as(features)
            if self.context
            else torch.zeros_like(features)
        )
        return self.head(torch.cat([features, shared], -1)).squeeze(-1)

    @classmethod
    def fit(cls, samples, seed, *, context=True, steps=700):
        if (
            samples.ndim != 3
            or samples.shape[-1] != 2
            or not len(samples)
            or samples.shape[1] < 2
            or not np.isfinite(samples).all()
        ):
            raise ValueError("Expected finite sets of role measurements")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            x = torch.FloatTensor(samples)
            net = cls(context)
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for _ in range(steps):
                batch = x[torch.randint(len(x), (64,))]
                # Mix intact sets, complete removals, sparse losses and
                # arbitrary fractions of missing parts in the same batch.
                p = torch.rand(64, 1)
                p[:16] = 0
                p[16:32] = 1
                p[32:48] = 1 / batch.shape[1]
                target = torch.rand(batch.shape[:2]) < p
                batch[:, :, 0] *= torch.where(
                    target, torch.rand_like(batch[:, :, 0]) * 0.1, 1.0
                )
                loss = F.binary_cross_entropy_with_logits(net(batch), target.float())
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def score(self, sample):
        return self(torch.FloatTensor(sample[None]))[0].numpy()

    def limit(self, samples):
        if not len(samples):
            raise ValueError("Expected normal calibration images")
        return max(0.0, max(float(self.score(x).max()) for x in samples))


@dataclass
class Visibility:
    assignment: object
    support: np.ndarray
    area: np.ndarray

    @classmethod
    def from_mass(cls, mass):
        a = mass.assignments["learned"]
        support = np.uint8(mass.seen.all(0))
        area = measure(a.labels, support, len(a.typical))
        if not area.all():
            raise ValueError("Every role needs visible training support")
        return cls(a, support, area)

    def describe(self, offset, material):
        labels, amount = self.assignment.observe(offset, material)
        visible = (
            measure(labels, shift(self.support, offset), len(self.area)) / self.area
        )
        return np.stack([amount, visible], axis=-1)

    def augment(self, mass, images, seed):
        rng = np.random.default_rng(seed)
        out = []
        for image in images:
            offset, material = mass.features(image)
            out.append(self.describe(offset, material))
            for _ in range(3):
                delta = np.rint(rng.uniform(-0.2, 0.2, 2) * image.shape[1::-1]).astype(
                    int
                )
                out.append(self.describe(offset + delta, shift(material, delta)))
        return np.stack(out)


@dataclass
class JointVacancy:
    scan: object
    mass: object
    stationary: object
    visibility: Visibility
    models: dict
    train_limits: dict

    @classmethod
    def fit(cls, scan, mass, stationary, train, seed):
        visibility = Visibility.from_mass(mass)
        samples = visibility.augment(mass, train, seed)
        models = {
            key: InventoryContext.fit(samples, seed, context=flag)
            for key, flag in (("local", False), ("joint", True))
        }
        return cls(
            scan,
            mass,
            stationary,
            visibility,
            models,
            {name: m.limit(samples) for name, m in models.items()},
        )

    def calibrate(self, images):
        limits = self.mass.calibrate(images)
        if limits["learned"]["limit"] is None:
            return None
        samples = np.stack(
            [self.visibility.describe(*self.mass.features(im)) for im in images]
        )
        return {
            "mass": limits,
            "scan": self.scan.calibrate(images),
            "validation": {name: m.limit(samples) for name, m in self.models.items()},
        }

    def predict(self, image, limits):
        _, absent = self.scan.masks(image, limits["scan"])["spatial"]
        extra, surplus = self.mass.masks(image, limits["mass"])["learned"]
        sample = self.visibility.describe(*self.mass.features(image))
        decisions = {"prior": absent}
        for name, model in self.models.items():
            scores = model.score(sample)
            val = limits["validation"][name]
            for label, limit in (
                (name, max(val, self.train_limits[name])),
                (name + "_validation", val),
            ):
                decisions[label] = sorted(
                    set(absent).union(np.flatnonzero(scores > limit).tolist())
                )
        structure = None
        if not absent and not surplus and self.stationary is not None:
            structure = erased(self.stationary, self.scan.frame, image)
        results = {}
        for name, roles in decisions.items():
            if roles or surplus:
                mask = self.mass.footprints(image, roles, extra)["repeat"]
            else:
                mask = (
                    structure
                    if structure is not None
                    else np.zeros(image.shape[:2], bool)
                )
            results[name] = (mask, roles)
        return results
