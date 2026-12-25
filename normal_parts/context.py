"""Learn normal relationships by reconstructing each part from all other parts."""

import numpy as np
import torch
from torch import nn


class ContextNet(nn.Module):
    def __init__(self, count, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(count * (dim + 1), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, dim),
        )

    def forward(self, codes):
        # A separate forward pass per destination keeps its own observation
        # out of its reconstruction, including during inference.
        n, k, _d = codes.shape
        mask = torch.eye(k, device=codes.device).view(1, k, k, 1).expand(n, -1, -1, -1)
        slots = torch.cat(((1 - mask) * codes[:, None], mask), dim=-1)
        return self.net(slots.flatten(2))

    @classmethod
    def _train(cls, codes, seed):
        torch.manual_seed(seed)
        x = torch.tensor(codes, dtype=torch.float32)
        model = cls(*x.shape[1:])
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(300):
            corrupted = x + torch.randn_like(x) * 0.04
            loss = (model(corrupted) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @classmethod
    def select(cls, codes, seed, groups=None):
        """Keep predictable features using out-of-sample, shuffled controls."""
        rng = np.random.default_rng(seed)
        if groups is None:
            groups = np.arange(len(codes))
        groups = np.asarray(groups)
        if groups.shape != (len(codes),):
            raise ValueError("Expected one source identifier per normal observation")
        ids = rng.permutation(np.unique(groups))
        if len(ids) < 6:
            return np.zeros(codes.shape[1:], dtype=bool)
        train = np.isin(groups, ids[: 2 * len(ids) // 3])
        # Keep all augmentations of one photograph in the same split.
        # Evaluate one random ordering per held-out image to avoid counting
        # duplicated observations as independent evidence.
        hold = [
            rng.choice(np.flatnonzero(groups == g)) for g in ids[2 * len(ids) // 3 :]
        ]
        model = cls._train(codes[train], seed)
        target = codes[hold].astype(np.float64)
        with torch.no_grad():
            pred = model(torch.tensor(target, dtype=torch.float32)).double().numpy()
        baseline = codes[train].mean(0)
        improves = ((pred - target) ** 2).mean(0) < ((baseline - target) ** 2).mean(0)
        pred -= pred.mean(0)
        target -= target.mean(0)
        scale = np.linalg.norm(pred, axis=0) * np.linalg.norm(target, axis=0)

        def correlation(values):
            return (pred * values).sum(0) / scale.clip(1e-9)

        # A feature competes with the strongest accidental correlation
        # across all destinations, including the other features.
        limit = max(correlation(rng.permutation(target)).max() for _ in hold)
        return improves & (correlation(target) > max(0, limit))

    @classmethod
    def fit(cls, codes, seed, *, groups=None):
        codes = np.asarray(codes)
        selected = cls.select(codes, seed, groups)
        model = cls._train(codes, seed)
        model.register_buffer("selected", torch.from_numpy(selected))
        x = torch.tensor(codes, dtype=torch.float32)
        with torch.no_grad():
            pred = model(x)
            residual = (pred - x).square().mean(-1).sqrt()
            # Predictability relative to a context-free mean. Constant
            # features need no relationship test.
            mean_err = (x - x.mean(0)).square().mean((0, 2))
            model.register_buffer(
                "gain", 1 - residual.square().mean(0) / mean_err.clamp(min=1e-6)
            )
            model.register_buffer("limit", model.errors(x, pred).amax(0) + 0.05)
        return model

    def errors(self, x, pred):
        squared = (x - pred).square() * self.selected
        return (squared.sum(-1) / self.selected.sum(-1).clamp_min(1)).sqrt()

    @torch.no_grad()
    def expected_variant(self, codes):
        """Reconstruct the global variant using only observations of the parts."""
        x = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
        return int(self(x[None])[0, 0].argmax())

    @torch.no_grad()
    def deviations(self, codes):
        x = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
        error = self.errors(x, self(x))
        return (error / self.limit).numpy()
