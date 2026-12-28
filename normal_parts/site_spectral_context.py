"""Learn how much of each healthy pattern to retain across collections."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def independent(bank, seed=109):
    """Permute photos separately at each location, keeping whole descriptors."""
    rng = np.random.default_rng(seed)
    flat = bank.reshape(len(bank), -1, bank.shape[-1])
    return np.stack(
        [rng.permutation(cell) for cell in flat.transpose(1, 0, 2)], axis=1
    ).reshape(bank.shape)


@dataclass
class Context:
    center: np.ndarray
    scale: np.ndarray
    basis: np.ndarray
    features: np.ndarray
    signal: np.ndarray
    noise: np.ndarray

    @classmethod
    def learn(cls, train, *, scramble=False):
        center, scale = train.mean(0), train.std(0).clip(3)
        bank = (train - center) / scale
        if scramble:
            bank = independent(bank)
        cells = bank.reshape(len(bank), -1, bank.shape[-1])
        a = cells.reshape(len(bank), -1)
        values, u = np.linalg.eigh((a @ a.T) / len(a))
        # Centering removes one dimension. Ignore any further null directions.
        keep = values > max(1e-6, float(values[-1]) * 1e-7)
        values = values[keep]
        basis = (u[:, keep].T @ a) / np.sqrt(values[:, None] * len(a))
        blocks = basis.reshape(len(values), *cells.shape[1:])
        covariance = np.einsum("nkd,nke->kde", cells, cells) / len(a)
        noise = np.einsum("nkd,kde,nke->n", blocks, covariance, blocks)
        peak = (blocks**2).sum(2).max(1)
        features = np.log(np.stack([values, noise, peak], 1).clip(1e-5))
        return cls(center, scale, basis, features, values, noise)

    def flatten(self, grids):
        return ((grids - self.center) / self.scale).reshape(len(grids), -1)

    def examples(self, val):
        energy = ((self.flatten(val) @ self.basis.T) ** 2).mean(0)
        return self.features, energy, self.noise

    def analytic(self, strength):
        return self.signal / (self.signal + strength * self.noise)

    @torch.no_grad()
    def gains(self, net):
        return net(torch.as_tensor(self.features, dtype=torch.float32))[:, 0].numpy()

    def score(self, grids, gains, refinements=2):
        """Reconstruct while limiting the contribution of high-error patches."""
        original = self.flatten(grids)
        current = original
        for step in range(refinements + 1):
            prediction = ((current @ self.basis.T) * gains) @ self.basis
            residual = (original - prediction).reshape(grids.shape)
            err = np.linalg.norm(residual, axis=-1)
            if step == refinements:
                return err
            limit = 2 * np.median(err, axis=(1, 2), keepdims=True)
            weight = np.minimum(1, limit / err.clip(1e-4))
            current = prediction + (residual * weight[..., None]).reshape(
                original.shape
            )


def fit(examples, seed, strength=0.25, steps=300):
    """Minimize expected reconstruction error under independent cell noise."""
    x, y, t = [
        torch.as_tensor(np.concatenate(a), dtype=torch.float32)
        for a in zip(*examples, strict=True)
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            gain = net(x)[:, 0]
            loss = ((1 - gain).square() * y + strength * gain.square() * t).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()
