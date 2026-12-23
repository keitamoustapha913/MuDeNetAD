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
    def fit(cls, codes, seed):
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
        model.eval()
        with torch.no_grad():
            pred = model(x)
            residual = (pred - x).square().mean(-1).sqrt()
            # Predictability relative to a context-free mean. Constant
            # features need no relationship test.
            mean_err = (x - x.mean(0)).square().mean((0, 2))
            model.register_buffer(
                "gain", 1 - residual.square().mean(0) / mean_err.clamp(min=1e-6)
            )
            model.register_buffer("limit", residual.amax(0) + 0.05)
        return model

    @torch.no_grad()
    def deviations(self, codes):
        x = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
        error = (x - self(x)).square().mean(-1).sqrt()
        return ((error / self.limit) * (self.gain > 0.5)).numpy()
