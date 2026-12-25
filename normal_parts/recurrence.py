"""Estimate the reliability of recurring points when detections are incomplete."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn


def match(rows):
    """Match each detection at most once, including views with extra points."""
    count = int(np.median([len(row) for row in rows]))
    if count < 2:
        return None
    centers = next((row.copy() for row in rows if len(row) == count), None)
    if centers is None:
        return None
    pairs = np.empty((len(rows), count, 2))
    for _ in range(6):
        pairs.fill(np.nan)
        for matched, row in zip(pairs, rows):
            i, j = linear_sum_assignment(cdist(centers, row))
            matched[i] = row[j]
        updated = np.nanmedian(pairs, axis=0)
        if np.array_equal(updated, centers):
            break
        centers = updated
    separation = cdist(centers, centers)
    np.fill_diagonal(separation, np.inf)
    gap = separation.min(1)
    if not gap.all():
        return None
    deviation = np.linalg.norm(pairs - centers, axis=2) / gap
    # Medians keep outliers from moving the assignments. Average the supported
    # observations to reduce rounding error on small, well-separated parts.
    keep = deviation < 1
    counts = keep.sum(0)
    if not counts.all():
        return None
    estimates = np.where(keep[..., None], pairs, 0).sum(0) / counts[:, None]
    return estimates, np.nan_to_num(deviation, nan=2)


def statistics(distance, extras):
    """Summarize typical error and the least reliable slot in each layout."""
    bounded = distance.clamp(max=1)
    missing = (distance >= 1).float()
    return torch.stack(
        [
            bounded.mean((1, 2)),
            bounded.mean(1).amax(1),
            missing.mean((1, 2)),
            missing.mean(1).amax(1),
            extras.mean(1),
        ],
        1,
    )


class RecurrenceNet(nn.Module):
    """Learn a monotone test of repeatability from simulated proposal errors."""

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(5, 16))
        self.bias = nn.Parameter(torch.randn(16))
        self.output = nn.Parameter(torch.zeros(16))
        self.offset = nn.Parameter(torch.tensor(1.0))

    def forward(self, errors):
        # Positive weights and a decreasing output prevent a noisier
        # measurement from increasing the evidence for a stable layout.
        h = torch.tanh(errors * 5 @ self.weights.exp() + self.bias)
        return self.offset - h @ self.output.exp()

    @staticmethod
    def simulations(step):
        # Generate deviations in units of local spacing, independent of
        # product, camera resolution, orientation and absolute coordinates.
        batch, views, count = 128, 44, 2 + step % 18
        shape = (batch, views, count)

        def draw():
            return torch.rand(batch, 1, 1)

        spread = 0.02 + 0.24 * draw()
        distance = torch.randn(*shape, 2).norm(dim=-1) * spread
        distance[torch.rand(shape) < draw() * 0.045] = 2
        extras = (torch.rand(shape) < draw() * 0.045).float()
        # Stable layouts can have occasional omissions and extra proposals.
        # Negatives lose spatial correspondence, counts or one particular slot.
        case = torch.randint(5, (batch, 1, 1))
        distance = torch.where(
            case == 1, (torch.rand_like(distance) * 0.8 + draw() * 0.4), distance
        )
        distance = torch.where(
            (case == 2) & (torch.rand(shape) < (0.12 + draw() * 0.6)), 2.0, distance
        )
        extras += ((case == 3) & (torch.rand(shape) < (0.12 + draw() * 0.6))).float()
        distance[:, :, 0] = torch.where(
            (case == 4).reshape(-1, 1) & (torch.rand(batch, views) < 0.6),
            2.0,
            distance[:, :, 0],
        )
        return statistics(distance, extras.mean(2)), (case.flatten() == 0).float()

    @classmethod
    def learn(cls, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
            for step in range(400):
                x, y = cls.simulations(step)
                loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return model.eval()

    @torch.no_grad()
    def evaluate(self, rows):
        result = match(rows)
        if result is None:
            return None
        centers, distance = result
        k = len(centers)
        extras = [max(0, len(row) - k) / k for row in rows]
        errors = statistics(
            torch.tensor(distance[None], dtype=torch.float32),
            torch.tensor([extras], dtype=torch.float32),
        )
        confidence = float(self(errors).sigmoid().item())
        return centers, confidence
