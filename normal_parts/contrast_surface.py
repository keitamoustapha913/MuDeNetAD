"""Learn local surface compatibility by perturbing normal color differences."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rim import CENTERS, profiles


def features(image, row):
    profile = profiles(image, row)
    mu, s = profile[..., :3], profile[..., 3:]
    inner = (mu[:, 2:-4] + mu[:, 1:-5]) / 2
    outer = (mu[:, 5:-1] + mu[:, 6:]) / 2
    return np.concatenate([outer, (s[:, 5:-1] + s[:, 6:]) / 2, inner - outer], 2)


def corrupt(a, mode):
    b = a.clone()
    if mode == "scale":
        b[:, -3:] *= torch.rand(len(a), 1) * 4 + 1
    elif mode == "noise":
        b[:, -3:] += torch.randn(len(a), 3) * torch.rand(len(a), 1) * 20
    else:
        raise ValueError(mode)
    return b


@dataclass
class ContrastNet:
    mean: torch.Tensor
    transform: torch.Tensor
    net: nn.Module

    @classmethod
    def fit(cls, values, seed, mode, steps=1500):
        x = torch.tensor(values)
        mu = x.mean(0)
        v, u = torch.linalg.eigh(torch.cov(x.T))
        transform = u / (v.clamp(min=0) + 0.01).sqrt()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(x.size(1), 80),
                nn.SiLU(),
                nn.Linear(80, 48),
                nn.SiLU(),
                nn.Linear(48, 1),
            )
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):
                a = x[torch.randint(len(x), (1024,))]
                b = corrupt(a, mode)
                z = torch.cat([a, b])
                y = model((z - mu) @ transform).view(2, -1)
                loss = F.softplus(y[0]).mean() + F.softplus(-y[1]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(mu, transform, model.eval())

    @torch.no_grad()
    def score(self, values):
        x = torch.from_numpy(values.reshape(-1, len(self.mean)))
        return (
            torch.cat(
                [self.net((p - self.mean) @ self.transform) for p in x.split(8192)]
            )
            .numpy()
            .reshape(values.shape[:-1])
        )


def interior(row):
    """Only score complete profiles within the detected component."""
    return np.linalg.norm(CENTERS + 0.5, axis=1) + 22 <= row[2]


@dataclass
class ContrastSurface:
    inventory: object
    models: list
    limits: dict

    @staticmethod
    def fit_models(values, seed):
        return [ContrastNet.fit(values, seed, mode) for mode in ("scale", "noise")]

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        def collect(images):
            for image in images:
                found = inventory.components(image)
                if found is None:
                    continue
                for row, kind in zip(*found, strict=True):
                    yield features(image, row), int(kind)

        examples = list(collect(train))
        held = list(collect(validation))
        if not examples or not held:
            return cls(inventory, [], {})
        x = np.stack([f for f, k in examples + held])
        labels = np.array([k for f, k in examples + held])
        values = x[: len(examples)].reshape(-1, 9)[::5].copy()
        models = cls.fit_models(values, seed)
        scores = np.stack([model.score(x).max(1) for model in models])
        kinds = set(labels[: len(examples)]) & set(labels[len(examples) :])
        limits = {int(k): scores[:, labels == k].max(1) for k in kinds}
        return cls(inventory, models, limits)

    def report(self):
        return {str(k): a.tolist() for k, a in self.limits.items()}

    def proposals(self, image):
        found = self.inventory.components(image)
        if found is None:
            return
        for row, kind in zip(*found, strict=True):
            if kind not in self.limits:
                continue
            f = features(image, row)
            scores = (
                np.stack([m.score(f) for m in self.models]) - self.limits[kind][:, None]
            )
            joint = scores.min(0)
            for name, field in (
                ("scale", scores[0]),
                ("noise", scores[1]),
                ("both", joint),
                ("interior", np.where(interior(row)[:, None], joint, -np.inf)),
            ):
                if field.max() <= 0:
                    continue
                j, k = np.unravel_index(field.argmax(), field.shape)
                center = np.rint(row[:2] + CENTERS[j] + 0.5).astype(int)
                yield name, center, 7 + 2 * k

    def predict(self, image):
        result = np.zeros(image.shape[:2], bool)
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        for label, (cx, cy), radius in self.proposals(image):
            if label == "interior":
                result |= (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
        return result if result.any() else None
