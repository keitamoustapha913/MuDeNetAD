"""Learn vacancy probabilities and pool plausible locations across normal roles."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .set_completion import hide_one
from .shared_completion import LayoutMemory


@dataclass
class RoleEvidence:
    features: torch.Tensor
    predictions: torch.Tensor
    centers: torch.Tensor
    scale: torch.Tensor

    def occupancy(self):
        return self.features[..., 0]

    def prior(self):
        empty = self.features[..., 3:]
        return ((empty / empty.sum(1, keepdim=True)) * self.predictions).sum(1).numpy()

    def hard(self):
        return self.predictions[
            torch.arange(len(self.features)), self.occupancy().argmin(1)
        ].numpy()


def associations(memory, visible):
    centers = torch.tensor(memory.centers, dtype=torch.float32)
    scale = torch.tensor(memory.scale, dtype=torch.float32)
    k = len(centers)
    if (
        visible.ndim != 3
        or visible.shape[1:] != (k - 1, 2)
        or not np.isfinite(visible).all()
    ):
        raise ValueError("Expected one missing landmark")
    delta = (torch.tensor(visible, dtype=torch.float32)[:, :, None] - centers) / scale
    distance = delta.square().sum(-1)
    affinity = (-0.5 * distance).softmax(-1)
    mass = affinity.sum(1)
    offsets = (affinity[..., None] * delta).sum(1) / mass.clamp_min(1)[..., None]
    return centers, scale, distance, affinity, mass, offsets


def evidence(memory, visible):
    centers, scale, distance, affinity, mass, offsets = associations(memory, visible)
    k = len(centers)
    layouts = memory.layouts
    estimates = []
    for j in range(k):
        known = np.delete(layouts, j, axis=1).reshape(len(layouts), -1)
        weights = np.linalg.solve(
            known.T @ known + 10 * np.eye(known.shape[1]), known.T @ layouts[:, j]
        )
        other = offsets[:, torch.arange(k) != j].flatten(1)
        estimates.append(other @ torch.tensor(weights, dtype=torch.float32))
    predictions = centers + scale * torch.stack(estimates, 1)
    features = torch.stack(
        [mass, affinity.amax(1), distance.amin(1).log1p(), (1 - affinity).prod(1)], -1
    )
    return RoleEvidence(features, predictions, centers, scale)


def examples(points):
    split = len(points) * 2 // 3
    memory = LayoutMemory.learn(points[:split])
    x, y = hide_one(points[split:])
    return evidence(memory, x), torch.tensor(y, dtype=torch.float32)


def source_key(source):
    """Canonicalize all inputs affecting sampling and gradient accumulation."""
    data, target = source
    return tuple(
        (tuple(t.shape), str(t.dtype), t.detach().numpy().tobytes())
        for t in (data.features, data.predictions, data.scale, target)
    )


class OccupancyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))

    def logits(self, features):
        return features[..., 3:].clamp_min(1e-12).log() + torch.tanh(
            self.score(features)
        )

    def forward(self, features, predictions):
        return (self.logits(features).softmax(1) * predictions).sum(1)

    @classmethod
    def transfer(cls, sources, seed, steps=600):
        """Keep the training schedule independent of source directory order."""
        if not sources:
            raise ValueError("Expected at least one source collection")
        return cls.fit(sorted(sources, key=source_key), seed, steps)

    @classmethod
    def fit(cls, sets, seed, steps=600):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for i in range(steps):
                data, y = sets[i % len(sets)]
                idx = torch.randint(len(y), (64,))
                pred = net(data.features[idx], data.predictions[idx])
                loss = ((pred - y[idx]) / data.scale.mean()).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, data):
        return self(data.features, data.predictions).numpy()


def choose(errors):
    """Select from normal validation deletions, with hard assignment on ties."""
    return min(("typical", "mass", "net"), key=errors.__getitem__)


def confirmed(preferred, scores, limits):
    """Use the least occupied role's regression if the first proposal is occupied."""
    for method in (preferred, "mass"):
        if scores[method] < limits[method]:
            return method
    return None
