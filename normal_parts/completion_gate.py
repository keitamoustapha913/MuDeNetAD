"""Combine hidden-part predictions using their agreement on each photograph."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .layout_prediction import LayoutPrediction
from .role_completion import RoleCompletion, RolePolicy
from .set_completion import hide_one


def candidates(layout, relative, visible, visual):
    return np.stack(
        [
            layout.slots.predict(visible),
            layout.pooled.predict(visible),
            np.broadcast_to(layout.mean, visual.shape),
            relative.predict(visible),
            visual,
        ],
        axis=1,
    )


class CompletionGate(nn.Module):
    """Mix locations by a softmax over the pairwise distances between estimates."""

    def __init__(self, count, scale, adaptive):
        super().__init__()
        self.register_buffer("scale", scale.clamp_min(1))
        self.logits = nn.Parameter(torch.zeros(count))
        self.adjust = (
            nn.Linear(count * (count - 1) // 2, count, bias=False) if adaptive else None
        )
        if adaptive:
            nn.init.zeros_(self.adjust.weight)

    def forward(self, positions):
        logits = self.logits
        if self.adjust is not None:
            i, j = torch.triu_indices(positions.size(1), positions.size(1), 1)
            differences = positions[:, i] - positions[:, j]
            distances = torch.linalg.vector_norm(differences, dim=-1)
            logits = logits + self.adjust(torch.log1p(distances / self.scale))
        return (positions * logits.softmax(-1).unsqueeze(-1)).sum(1)

    @classmethod
    def fit(cls, positions, target, *, adaptive=True, steps=150):
        if steps < 1:
            raise ValueError("Need at least one optimization step")
        x = torch.tensor(positions, dtype=torch.float32)
        y = torch.tensor(target, dtype=torch.float32)
        if (
            x.ndim != 3
            or x.size(2) != 2
            or x.size(1) < 2
            or not len(x)
            or y.shape != (len(x), 2)
        ):
            raise ValueError("Expected candidate coordinates and a target per deletion")
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("Nonfinite point")
        errors = x - y[:, None]
        scale = errors.square().sum(-1).mean(0).min().sqrt()
        with torch.random.fork_rng(devices=[]):
            net = cls(x.size(1), scale, adaptive)
            opt = torch.optim.AdamW(net.parameters(), lr=0.05)
            for _ in range(steps):
                loss = ((net(x) - y) / net.scale).square().sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, positions):
        return self(torch.tensor(positions, dtype=torch.float32)).numpy()


METHODS = ("slots", "pooled", "mean", "relative", "visual")


def calibrate(layout, visual, train, val, pred):
    visible, target = hide_one(val)
    error = float(np.mean(((pred - target) ** 2).sum(1)) ** 0.5)
    prior = RolePolicy.calibrate(layout, visual, train, val, error)
    selected = "visual" if prior.use_visual else prior.baseline["selected"]
    return prior, selected, candidates(layout, prior.relative, visible, pred), target


def crossfit(layout, visual, train, val, pred):
    """Hold out entire validation photographs, including all their deletions."""
    if len(val) < 4:
        raise ValueError("Need at least four calibration photographs")
    estimates = pred.reshape(val.shape)
    errors = {"policy": 0.0, "adaptive": 0.0}
    for held in np.array_split(np.arange(len(val)), min(5, len(val))):
        fit = np.ones(len(val), dtype=bool)
        fit[held] = False
        prior, selected, x, y = calibrate(
            layout, visual, train, val[fit], estimates[fit].reshape(-1, 2)
        )
        visible, truth = hide_one(val[held])
        z = candidates(layout, prior.relative, visible, estimates[held].reshape(-1, 2))
        for name, guess in (
            ("policy", z[:, METHODS.index(selected)]),
            ("adaptive", CompletionGate.fit(x, y).predict(z)),
        ):
            errors[name] += float(((guess - truth) ** 2).sum())
    return {k: (v / len(pred)) ** 0.5 for k, v in errors.items()}


@dataclass
class GatedCompletion:
    prior: RolePolicy
    gate: CompletionGate
    errors: dict

    @classmethod
    def fit(cls, train, train_views, validation, validation_views, seed):
        layout = LayoutPrediction.fit(train, seed)
        visual = RoleCompletion.fit(train, train_views, seed)
        visible, _ = hide_one(validation)
        points = visual.predict(visible, hide_one(validation_views)[0])
        return cls.from_predictions(layout, visual, train, validation, points)

    @classmethod
    def from_predictions(cls, layout, visual, train, val, pred):
        errors = crossfit(layout, visual, train, val, pred)
        prior, _, x, y = calibrate(layout, visual, train, val, pred)
        return cls(prior, CompletionGate.fit(x, y), errors)

    @property
    def selected(self):
        return min(self.errors, key=self.errors.get)

    def predict(self, visible, views):
        if self.selected == "policy":
            return self.prior.predict(visible, views)
        return self.gate.predict(
            candidates(
                self.prior.coordinates,
                self.prior.relative,
                visible,
                self.prior.visual.predict(visible, views),
            )
        )
