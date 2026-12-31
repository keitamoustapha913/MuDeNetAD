"""Learn spatial pooling and broadcast weights by predicting hidden blocks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def folds(h, w, width, dy=0, dx=0):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return (((y + dy) // width + (x + dx) // width) % 2).flatten()


class MaskedPool(nn.Module):
    def __init__(self, sites, channels, slots=8):
        super().__init__()
        self.collect = nn.Parameter(torch.randn(sites, slots) * 0.1)
        self.broadcast = nn.Parameter(torch.randn(sites, slots) * 0.1)
        size = slots * channels
        self.decoder = nn.Sequential(
            nn.Linear(size, 128), nn.SiLU(), nn.Linear(128, size)
        )

    def forward(self, x, visible):
        weights = self.collect.softmax(1) * visible[:, None]
        pooled = (weights.T / weights.sum(0).clamp_min(1e-6)[:, None]) @ x
        values = self.decoder(pooled.flatten(1)).reshape_as(pooled)
        return self.broadcast.softmax(1) @ values

    @classmethod
    def fit(cls, train, seed, steps=600, learned=True):
        x = torch.as_tensor(train, dtype=torch.float32)
        n, h, w, c = x.shape
        x = x.reshape(n, h * w, c)
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(0.01)
        x = (x - mean) / scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(h * w, c)
            net.collect.requires_grad_(learned)
            net.broadcast.requires_grad_(learned)
            opt = torch.optim.AdamW(
                [
                    {"params": [net.collect, net.broadcast], "lr": 0.04},
                    {"params": net.decoder.parameters(), "lr": 0.003},
                ]
            )
            for _ in range(steps):
                width = int(torch.randint(2, 10, ()))
                dy, dx, parity = torch.randint(18, (3,)).tolist()
                hidden = folds(h, w, width, dy, dx) == parity % 2
                batch = x[torch.randint(n, (16,))]
                residual = net(batch, ~hidden) - batch
                loss = (
                    residual.square().mean((0, 2)) * hidden
                ).sum() / hidden.sum().clamp_min(1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.register_buffer("mean", mean)
        net.register_buffer("scale", scale)
        net.grid = (h, w)
        return net.eval()

    @torch.no_grad()
    def reconstruct(self, data):
        h, w = self.grid
        x = (
            torch.as_tensor(data, dtype=torch.float32).flatten(1, 2) - self.mean
        ) / self.scale
        result = torch.zeros_like(x)
        for width in [3, 7]:
            for parity in [0, 1]:
                hidden = folds(h, w, width) == parity
                result += self(x, ~hidden) * hidden[None, :, None] * 0.5
        return x.numpy(), result.numpy()

    @torch.no_grad()
    def groups(self):
        return self.broadcast.argmax(1).numpy().reshape(self.grid)


def residual(x, pred, grid):
    return np.mean((x - pred) ** 2, axis=-1).reshape(len(x), *grid)


def maps(valid, query, labels):
    def smooth(batch):
        return np.stack([cv.GaussianBlur(row, (3, 3), 0.8) for row in batch])

    scale = np.maximum(valid.mean(0), 0.1)
    v, q = smooth(valid / scale), smooth(query / scale)
    dense = q > v.max()
    grouped = np.zeros_like(dense)
    for k in np.unique(labels):
        mask = labels == k
        grouped[:, mask] = (q[:, mask].mean(1) > v[:, mask].mean(1).max())[:, None]
    return {"dense": dense, "group": grouped, "union": dense | grouped}
