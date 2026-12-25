"""Learn to select one missing role without averaging distinct positions."""

import numpy as np
import torch
from torch import nn


def pick(data, logits):
    return data.predictions[torch.arange(len(logits)), logits.argmax(1)].numpy()


@torch.no_grad()
def strongest(net, data):
    return pick(data, net.logits(data.features).squeeze(-1))


class RoleChoice(nn.Module):
    def __init__(self, bounded=True):
        super().__init__()
        self.bounded = bounded
        self.score = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, features):
        if not self.bounded:
            return self.score(features).squeeze(-1)
        # Convert log(1 + squared distance) to d² / (1 + d²).
        x = features.clone()
        x[..., 2] = -torch.expm1(-x[..., 2])
        return self.score(x).squeeze(-1)

    @classmethod
    def fit(cls, sets, seed, steps=600, *, bounded=True):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(bounded)
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            labels = [
                (a.predictions - y[:, None]).square().sum(-1).argmin(1) for a, y in sets
            ]
            for i in range(steps):
                j = i % len(sets)
                data, y = sets[j]
                idx = torch.randint(len(y), (64,))
                loss = nn.functional.cross_entropy(
                    net(data.features[idx]), labels[j][idx]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, data):
        return pick(data, self(data.features))

    @torch.no_grad()
    def endpoints(self, data):
        logits = self(data.features)
        return data.centers[logits.argmax(1)].numpy(), pick(data, logits)

    def calibrate(self, data, target):
        """Least squares shrinkage on normal validation deletions."""
        center, regression = self.endpoints(data)
        offset = regression - center
        denom = np.sum(offset**2)
        return (
            float(np.clip(np.sum(offset * (target - center)) / denom, 0, 1))
            if denom
            else 0.0
        )

    def adjusted(self, data, weight):
        center, regression = self.endpoints(data)
        return (1 - weight) * center + weight * regression
