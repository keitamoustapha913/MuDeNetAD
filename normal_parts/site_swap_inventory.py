"""Form a soft inventory of visual words in each grid cell and across the photo."""

from dataclasses import dataclass

import numpy as np
import torch

from .grid_context import describe
from .site_distant_swap import swaps


def samples(image):
    small = describe(image, 64)
    return (
        small.reshape(16, 4, 16, 4, 6).transpose(0, 2, 1, 3, 4).reshape(16, 16, 16, 6)
    )


def distances(a, b):
    return np.maximum(
        (a * a).sum(-1, keepdims=True) + (b * b).sum(-1) - 2 * (a @ b.T), 0
    )


@dataclass
class Vocabulary:
    center: np.ndarray
    scale: np.ndarray
    words: np.ndarray

    @classmethod
    def learn(cls, bank, seed=109, count=24):
        rng = np.random.default_rng(seed)
        flat = bank.reshape(-1, bank.shape[-1])
        x = flat[rng.choice(len(flat), min(32768, len(flat)), replace=False)]
        center = x.mean(0)
        scale = x.std(0).clip(4)
        z = (x - center) / scale
        words = z[rng.choice(len(z), count, replace=False)].copy()
        for _ in range(20):
            ids = distances(z, words).argmin(1)
            for k in range(count):
                if (ids == k).any():
                    words[k] = z[ids == k].mean(0)
        return cls(center, scale, words)

    def encode(self, grids):
        n, h, w, m, d = grids.shape
        z = (grids.reshape(-1, d) - self.center) / self.scale
        dist = distances(z, self.words)
        # Normalize by local ambiguity, keeping near-exact observations sharp.
        prob = (dist + 0.05) ** -2
        prob /= prob.sum(1, keepdims=True)
        return prob.reshape(n, h, w, m, -1).mean(3)


def encode(model, grids):
    return np.concatenate(
        [model.encode(grids[i : i + 16]) for i in range(0, len(grids), 16)]
    )


def precision(totals):
    # Regularize nearly dependent counts, including the fixed sum constraint.
    centered = totals - totals.mean(0)
    cov = centered.T @ centered / len(totals)
    return np.linalg.inv(cov + np.eye(len(cov), dtype="f") * 0.25)


@dataclass
class Inventory:
    center: np.ndarray
    spread: np.ndarray
    total_scale: np.ndarray
    inverse: np.ndarray

    @classmethod
    def learn(cls, bank):
        totals = bank.sum((1, 2))
        return cls(
            bank.mean(0),
            bank.std(0).clip(0.025),
            totals.std(0).clip(0.5),
            precision(totals),
        )

    def features(self, grid):
        delta = grid - self.center
        local = abs(delta) / self.spread
        imbalance = delta.sum((1, 2))
        marginal = imbalance / self.total_scale
        conditional = (imbalance @ self.inverse) / np.sqrt(self.inverse.diagonal())
        base = [
            abs(delta).sum(3),
            np.log1p(local.max(3)),
            np.log1p(np.linalg.norm(local, axis=3)),
            np.square(np.sqrt(grid) - np.sqrt(self.center)).sum(3),
        ]
        for evidence in (marginal, conditional):
            z = evidence[:, None, None, :]
            for source in (grid, self.center, delta):
                credit = source * z
                base.extend([credit.max(3), -credit.min(3), credit.sum(3)])
        return np.stack(base, 3).astype("f")


def examples(model, grids, seed, *, paired=False):
    moved, mask, donor = swaps(grids, seed)
    if seed % 2:
        _, source, _ = swaps(grids, seed + 100)
        moved[mask] = grids[donor][source]
    features = model.features(moved)
    rng = np.random.default_rng(seed)
    negatives = np.stack(
        [rng.choice(np.flatnonzero(~row), row.sum(), replace=True) for row in mask]
    )
    other = features.reshape(len(features), -1, features.shape[-1])[
        np.arange(len(features))[:, None], negatives
    ]
    pairs = np.stack([features[mask], other.reshape(-1, features.shape[-1])], 1)
    if paired:
        # Contrast each changed cell with its own intact counterpart as well.
        same = np.stack([features[mask], model.features(grids)[mask]], 1)
        pairs = np.concatenate([pairs, same])
    return torch.from_numpy(pairs)


@torch.random.fork_rng(devices=[])
def fit(groups, seed, *, local=False, steps=400):
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(groups[0].shape[-1], 24),
        nn.SiLU(),
        nn.Linear(24, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        group = groups[step % len(groups)]
        batch = group[torch.randint(len(group), (256,))]
        if local:
            batch[..., 4:] = 0
        pos, neg = net(batch).unbind(1)
        loss = nn.functional.softplus(neg - pos).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(model, grids, nets):
    x = torch.from_numpy(model.features(grids))
    local = x.clone()
    local[..., 4:] = 0
    return np.stack(
        [
            x[..., 2].numpy(),
            *[
                net(local if restricted else x).squeeze(-1).numpy()
                for net, restricted in nets
            ],
        ]
    ).reshape(1 + len(nets), len(x), -1)
