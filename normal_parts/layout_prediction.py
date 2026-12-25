"""Choose between recurring slots and mobile parts by normal-image prediction."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .set_completion import SetCompletion, hide_one


class PooledCompletion(nn.Module):
    """Predict an unseen point from its neighbors without assigning spatial roles."""

    def __init__(self, examples):
        super().__init__()
        mean = examples.mean((0, 1))
        scale = (examples - mean).square().sum(-1).mean().sqrt()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale.clamp_min(0.01))
        self.encode = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 32))
        self.decode = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, visible):
        features = self.encode((visible - self.mean) / self.scale)
        return self.decode(features.sum(1)) * self.scale + self.mean

    @classmethod
    def fit(cls, points, seed, *, steps=400):
        visible, target = map(torch.FloatTensor, hide_one(points))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(torch.FloatTensor(points))
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                ids = torch.randint(len(visible), (128,))
                error = (net(visible[ids]) - target[ids]) / net.scale
                loss = error.square().sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, visible):
        return self(torch.FloatTensor(visible)).numpy()


@dataclass
class LayoutPrediction:
    slots: SetCompletion
    pooled: PooledCompletion
    mean: np.ndarray

    @classmethod
    def fit(cls, points, seed):
        if (
            points.ndim != 3
            or points.shape[1] < 2
            or points.shape[2] != 2
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected finite sets of at least two 2D landmarks")
        return cls(
            SetCompletion.fit(points, seed),
            PooledCompletion.fit(points, seed),
            points.mean((0, 1)),
        )

    def errors(self, points):
        if (
            points.ndim != 3
            or points.shape[1:] != (len(self.slots.centers), 2)
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected complete landmark sets with the fitted count")
        visible, target = hide_one(points)

        def rmse(prediction):
            return float(np.sqrt(np.mean(np.sum((prediction - target) ** 2, axis=-1))))

        return {
            "slots": rmse(self.slots.predict(visible)),
            "pooled": rmse(self.pooled.predict(visible)),
            "mean": rmse(self.mean),
        }

    def select(self, validation):
        errors = self.errors(validation)
        if not np.isfinite(list(errors.values())).all():
            raise ValueError("Nonfinite layout prediction error")
        return {
            "fixed": errors["slots"] < min(errors["pooled"], errors["mean"]),
            "validation": errors,
            "deletions": int(np.prod(validation.shape[:2])),
        }


def choose_layout(model, train, validation, seed):
    def points(images):
        return np.stack([model.locate(im)[0][: model.count] for im in images])

    predictor = LayoutPrediction.fit(points(train), seed)
    return predictor.select(points(validation))
