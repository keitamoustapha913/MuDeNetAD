"""Score candidate masks using the extent of high responses on normal exchanges."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .context_repair import Repair, exchange

WINDOWS = (1, 3, 5, 9, 16)
NAMES = (
    "peak",
    "window3",
    "window5",
    "window9",
    "mean",
    "top9",
    "top25",
    "top81",
    "learned",
    "unordered",
    "rank",
    "rank_unordered",
    "uniform",
)


def statistics(fields):
    """Distinguish contiguous squares from equally many high cells anywhere."""
    grids = torch.as_tensor(fields, dtype=torch.float32)
    if (
        grids.ndim != 3
        or grids.shape[1:] != (16, 16)
        or not torch.isfinite(grids).all()
    ):
        raise ValueError("Expected finite 16 by 16 maps")
    flat = grids.flatten(1).sort(descending=True).values
    local = [
        F.avg_pool2d(grids[:, None], k, stride=1).flatten(1).amax(1) for k in WINDOWS
    ]
    return torch.stack([*local, *(flat[:, : k * k].mean(1) for k in WINDOWS[1:-1])], 1)


def examples(train, head):
    """Estimate mask quality on clean and edited queries outside the fitted reference."""
    split = len(train) * 2 // 3
    normal = train[split:]
    edits, labels = zip(*(exchange(normal, i) for i in range(71, 75)), strict=True)
    data = Repair.fit(train[:split]).describe(np.concatenate([normal, *edits]))[2]
    targets = np.concatenate([np.zeros_like(labels[0]), *labels])
    fields = head.score(data)
    proposals = fields > fields.max((1, 2), keepdims=True) * 0.5
    dice = (
        2
        * (proposals * targets).sum((1, 2))
        / (proposals.sum((1, 2)) + targets.sum((1, 2))).clip(1)
    )
    return statistics(fields), torch.tensor(dice, dtype=torch.float32)


@dataclass
class Quality:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor
    ordered: bool

    @classmethod
    def fit(cls, x, y, seed, *, ordered, steps=300):
        center = x.mean(0)
        scale = x.std(0).clamp_min(0.0001)
        data = (x - center) / scale
        if not ordered:
            data[:, 1:4] = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.006)
            for _ in range(steps):
                idx = torch.randint(len(y), (64,))
                logits = net(data[idx]).flatten()
                loss = F.binary_cross_entropy_with_logits(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), center, scale, ordered)

    @torch.no_grad()
    def score(self, x):
        data = (x - self.center) / self.scale
        if not self.ordered:
            data[:, 1:4] = 0
        return self.net(data).flatten()


def scores(fields, models):
    x = statistics(fields)
    return torch.column_stack([x, *(model.score(x) for model in models)]).numpy()


def proposal(field, shape):
    return cv.resize(field, shape[::-1]) > float(field.max()) * 0.5


def predict(field, shape, model, limit):
    score = model.score(statistics(field[None])).item()
    return proposal(field, shape) if score > limit else np.zeros(shape, bool)


@dataclass
class RankPool:
    """A nonnegative mixture that ranks useful exchanges above clean images."""

    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def fit(cls, x, y, n, *, ordered=True, steps=160):
        if not 1 < n < len(x) or len(x) != len(y) or y[:n].any():
            raise ValueError("Expected clean examples followed by edits")
        center = x[:n].mean(0)
        scale = x[:n].std(0).clamp_min(0.001)
        data = torch.asinh((x - center) / scale)
        logits = torch.zeros(x.shape[1], requires_grad=True)
        allowed = torch.ones_like(logits, dtype=torch.bool)
        if not ordered:
            allowed[1:4] = False
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(steps):
            weights = logits.masked_fill(~allowed, -torch.inf).softmax(0)
            score = data @ weights
            pair = score[:n][None, :] - score[n:, None]
            loss = (F.softplus(pair) * y[n:, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return cls(
            center, scale, logits.detach().masked_fill(~allowed, -torch.inf).softmax(0)
        )

    def score(self, x):
        return torch.asinh((x - self.center) / self.scale) @ self.weights
