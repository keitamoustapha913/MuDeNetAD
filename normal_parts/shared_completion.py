"""Learn how much to trust complete normal layouts when one part is hidden."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .landmark_targets import correspondence
from .set_completion import hide_one


@dataclass
class Queries:
    features: torch.Tensor
    values: torch.Tensor
    centers: np.ndarray
    scale: np.ndarray
    linear: np.ndarray

    def project(self, offsets):
        return self.centers + offsets.numpy() * self.scale

    def kernel(self, temperature):
        distance = self.features[:, :, 1].square()
        return self.project(
            ((-temperature * distance).softmax(1).unsqueeze(-1) * self.values).sum(1)
        )


@dataclass
class LayoutMemory:
    centers: np.ndarray
    scale: np.ndarray
    layouts: np.ndarray

    @classmethod
    def learn(cls, points, *, shuffle=None):
        if (
            points.ndim != 3
            or points.shape[2] != 2
            or min(points.shape[:2]) < 2
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected complete finite layouts")
        ordered = correspondence(points)
        center = ordered.mean(0)
        scale = ordered.std(0).clip(1)
        layouts = (ordered - center) / scale
        if shuffle is not None:
            rng = np.random.default_rng(shuffle)
            for column in range(points.shape[1]):
                layouts[:, column] = rng.permutation(layouts[:, column])
        return cls(center, scale, layouts)

    def query(self, visible):
        """Associate only the survivors. The query contains no hidden coordinates."""
        k = len(self.centers)
        if (
            visible.ndim != 3
            or visible.shape[1:] != (k - 1, 2)
            or not len(visible)
            or not np.isfinite(visible).all()
        ):
            raise ValueError("Expected one missing landmark")
        ids = np.stack(
            [linear_sum_assignment(cdist(a, self.centers))[1] for a in visible]
        )
        missing = k * (k - 1) // 2 - ids.sum(1)
        v = (visible - self.centers[ids]) / self.scale[ids]
        ordered = v[np.arange(len(v))[:, None], ids.argsort(1)].reshape(len(v), -1)
        fields = np.empty((len(v), len(self.layouts), 6), dtype="f")
        linear = np.empty((len(v), 2))
        for j in np.unique(missing):
            mask = missing == j
            query = ordered[mask]
            known = np.delete(self.layouts, j, 1).reshape(len(self.layouts), -1)
            target = self.layouts[:, j]
            weights = np.linalg.solve(
                known.T @ known + 10 * np.eye(known.shape[1]), known.T @ target
            )
            projected = known @ weights
            pred = query @ weights
            linear[mask] = pred
            d = cdist(query, known, "sqeuclidean") / known.shape[1]
            e = cdist(pred, projected, "sqeuclidean") / 2
            fields[mask, :, :4] = np.stack(
                [np.log1p(d), np.sqrt(d), np.log1p(e), np.sqrt(e)], -1
            )
            fields[mask, :, 4:] = [projected.std(), 1 / np.sqrt(k - 1)]
        centers = self.centers[missing]
        scale = self.scale[missing]
        values = torch.tensor(
            self.layouts.transpose(1, 0, 2)[missing], dtype=torch.float32
        )
        return Queries(
            torch.from_numpy(fields), values, centers, scale, centers + linear * scale
        )


def training(points):
    split = len(points) * 2 // 3
    memory = LayoutMemory.learn(points[:split])
    visible, target = hide_one(points[split:])
    queries = memory.query(visible)
    labels = torch.tensor(
        (target - queries.centers) / queries.scale, dtype=torch.float32
    )
    return queries.features, queries.values, labels


class LayoutAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, features, values):
        return (self.score(features).softmax(1) * values).sum(1)

    @classmethod
    def fit(cls, sets, seed, steps=500):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
            for step in range(steps):
                features, values, target = sets[step % len(sets)]
                idx = torch.randint(len(target), (32,))
                loss = (net(features[idx], values[idx]) - target[idx]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, queries):
        result = torch.cat(
            [
                self(x, v)
                for x, v in zip(
                    queries.features.split(128), queries.values.split(128), strict=True
                )
            ]
        )
        return queries.project(result)
