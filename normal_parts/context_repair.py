"""Measure the change in distant prediction errors after repairing one cell."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .distant_prediction import partitions
from .grid_context import SIZE


def coefficients(train):
    """Return the linear map used by the hidden-block predictor."""
    width = np.prod(train.shape[1:])
    matrix = np.zeros((width, width), "f")
    ids = np.arange(width).reshape(train.shape[1:])
    for hidden, visible in partitions():
        x = train[:, visible].reshape(len(train), -1)
        y = train[:, hidden].reshape(len(train), -1)
        gram = x @ x.T / x.shape[1]
        weights = np.linalg.solve(gram + 0.25 * np.eye(len(train)), y)
        matrix[np.ix_(ids[visible].ravel(), ids[hidden].ravel())] = (
            x.T @ weights / x.shape[1]
        )
    return matrix


def effects(residual, matrix):
    """Exact change in error outside each candidate cell, grouped by channel."""
    r = residual.reshape(len(residual), -1)
    width = residual.shape[-1]
    blocks = matrix.reshape(-1, width, matrix.shape[1])
    gram = blocks @ blocks.transpose(0, 2, 1)
    local = r.reshape(len(r), -1, width)
    linear = (r @ matrix.T).reshape(local.shape)
    penalty = np.einsum("bci,cij->bcj", local, gram)
    return (-local * (2 * linear + penalty)).reshape(residual.shape)


@dataclass
class Repair:
    center: np.ndarray
    scale: np.ndarray
    matrix: np.ndarray

    @classmethod
    def fit(cls, train):
        mean = train.mean(0)
        scale = train.std(0).clip(3)
        a, b = np.array_split((train - mean) / scale, 2)
        return cls(mean, scale, (coefficients(a) + coefficients(b)) / 2)

    def describe(self, query):
        x = (query - self.center) / self.scale
        residual = x - (x.reshape(len(x), -1) @ self.matrix).reshape(x.shape)
        impact = effects(residual, self.matrix)
        return (
            residual,
            impact,
            np.arcsinh(np.concatenate([abs(x), abs(residual), impact], -1)),
        )


def exchange(images, seed):
    """Move a rectangle of measurements from another normal photo at the same site."""
    rng = np.random.default_rng(seed)
    edited = images.copy()
    masks = np.zeros(images.shape[:3], "f")
    for i in range(len(images)):
        j = (i + rng.integers(1, len(images))) % len(images)
        h, w = rng.integers(2, 9, size=2)
        y, x = rng.integers([SIZE - h + 1, SIZE - w + 1])
        edited[i, y : y + h, x : x + w] = images[j, y : y + h, x : x + w]
        masks[i, y : y + h, x : x + w] = 1
    return edited, masks


def training(train):
    split = len(train) * 2 // 3
    model = Repair.fit(train[:split])
    normal = train[split:]
    edits, labels = zip(*(exchange(normal, i) for i in range(4)), strict=True)
    data = model.describe(np.concatenate([normal, *edits]))[2]
    targets = np.concatenate([np.zeros_like(labels[0]), *labels])
    return torch.from_numpy(data).permute(0, 3, 1, 2), torch.from_numpy(targets)[
        :, None
    ]


class RepairNet(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(18, 20, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(20, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )

    @classmethod
    def fit(cls, sets, seed, *, repair, steps=500):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls().to(memory_format=torch.channels_last)
            net.repair = repair
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for i in range(steps):
                x, y = sets[i % len(sets)]
                idx = torch.randint(len(x), (16,))
                data = x[idx]
                if not repair:
                    data[:, 12:] = 0
                logits = net(data.contiguous(memory_format=torch.channels_last))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, y[idx], pos_weight=torch.tensor(6.0)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def score(self, data):
        x = torch.from_numpy(data).permute(0, 3, 1, 2)
        if not self.repair:
            x = x.clone()
            x[:, 12:] = 0
        return nn.functional.softplus(self(x)[:, 0]).numpy()
