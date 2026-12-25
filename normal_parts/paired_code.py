"""Learn a shared direction for a component and its surrounding product."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn.functional import normalize

from .context_views import collect, features, observe
from .landmark_targets import correspondence


class Encoder(nn.Module):
    def __init__(self, examples):
        super().__init__()
        x = torch.as_tensor(examples, dtype=torch.float32)
        self.register_buffer("center", x.mean(0))
        self.register_buffer(
            "scale", (x - self.center).square().mean().sqrt().clamp_min(0.001)
        )
        self.net = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(self, values):
        x = torch.as_tensor(values, dtype=torch.float32)
        return normalize(self.net((x - self.center) / self.scale))


def fit_pair(x, y, seed):
    """Treat the diagonal of each batch as genuine in both retrieval directions."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Expected paired normal observations")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        a, b = Encoder(x), Encoder(y)
        opt = torch.optim.AdamW([*a.parameters(), *b.parameters()], lr=0.005)
        for _ in range(60):
            ids = torch.randperm(len(x))[:128].numpy()
            r = (a(x[ids]) @ b(y[ids]).T) * 2
            loss = -r.diag().mean() + 0.5 * (
                r.logsumexp(0).mean() + r.logsumexp(1).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return a.eval(), b.eval()


def reliable(scores):
    """Opposite directions must be typical after breaking the pairing."""
    typical = float(np.median(scores[~np.eye(len(scores), dtype=bool)]))
    weakest = float(scores.diagonal().min())
    return typical < 0 and weakest > -typical, [weakest, typical]


@dataclass
class PairedCode:
    centers: np.ndarray
    radius: int
    networks: dict
    evidence: list

    @classmethod
    def learn(cls, train, val, rows, seed, *, shuffle=False):
        points = rows["train"][:, :-1, :2]
        centers = correspondence(points).mean(0)
        radius = max(1, round(float(rows["radius"]) * max(train.shape[1:3]) / 96))
        patches, y = collect(train, points, centers, radius)
        checks, v = collect(val, rows["val"][:, :-1, :2], centers, radius)
        x, u = features(patches), features(checks)
        if shuffle:
            y = np.random.default_rng(seed).permutation(y)
        links = {}
        evidence = []
        for j in range(len(centers)):
            a, b = fit_pair(x[:, j], y, seed)
            with torch.no_grad():
                keep, stats = reliable((a(u[:, j]) @ b(v).T).numpy())
            evidence.append(stats)
            if keep:
                links[j] = (a, b)
        return cls(centers, radius, links, evidence)

    @torch.no_grad()
    def conflicts(self, image, row):
        if not self.networks:
            return {}
        points = row[:-1, :2]
        order = linear_sum_assignment(cdist(self.centers, points))[1]
        patches, hist = observe(image, points[order], self.radius)
        x = features(patches[None])[0]
        return {
            j: points[order[j]]
            for j, (a, b) in self.networks.items()
            if (a(x[j : j + 1]) * b(hist[None])).sum() < 0
        }
