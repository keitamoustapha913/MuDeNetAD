"""Predict a removed landmark from an unordered set of visible coordinates."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .landmark_targets import correspondence


def hide_one(points):
    """Make every deletion without revealing the missing index to the model."""
    n, k, d = points.shape
    keep = ~np.eye(k, dtype=bool)
    return points[:, keep.nonzero()[1]].reshape(n * k, k - 1, d), points.reshape(-1, d)


def unmatched(visible, centers):
    """Spatial matching control, with no access to the removed point."""
    result = []
    for row in visible:
        _, used = linear_sum_assignment(cdist(row, centers))
        result.append(np.delete(centers, used, axis=0)[0])
    return np.stack(result)


class SetCompletion(nn.Module):
    def __init__(self, ordered):
        super().__init__()
        centers = torch.tensor(ordered.mean(0), dtype=torch.float32)
        scale = torch.tensor(ordered.std(0), dtype=torch.float32).clamp_min(1)
        self.register_buffer("centers", centers)
        self.register_buffer("scale", scale)
        self.affinity = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.readout = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 3))
        self.context = nn.Linear(3 * len(centers), 2 * len(centers), bias=False)

    def forward(self, visible):
        delta = (visible[:, :, None] - self.centers) / self.scale
        score = -0.5 * delta.square().sum(-1) + self.affinity(delta).squeeze(-1)
        weight = score.softmax(2)
        mass = weight.sum(1)
        offsets = (weight.unsqueeze(-1) * delta).sum(1)
        features = torch.cat([mass.unsqueeze(-1), offsets], -1)
        out = self.readout(features)
        residual = self.context(features.flatten(1)).reshape_as(offsets)
        return out[..., 0], self.centers + (out[..., 1:] + residual) * self.scale

    @classmethod
    def fit(cls, train, seed):
        ordered = correspondence(train)
        x, y = [torch.tensor(a, dtype=torch.float32) for a in hide_one(ordered)]
        labels = torch.arange(train.shape[1]).repeat(len(train))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(ordered)
            opt = torch.optim.Adam(net.parameters(), lr=0.01)
            for _ in range(300):
                idx = torch.randint(len(x), (128,))
                logits, guesses = net(x[idx])
                roles = labels[idx]
                error = (guesses[torch.arange(len(idx)), roles] - y[idx]) / net.scale[
                    roles
                ]
                loss = (
                    nn.functional.cross_entropy(logits, roles) + error.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, visible):
        logits, guesses = self(torch.tensor(visible, dtype=torch.float32))
        return guesses[torch.arange(len(visible)), logits.argmax(1)].numpy()
