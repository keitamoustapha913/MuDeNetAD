"""Learn additive relationships without object proposals or assigned part types."""

from dataclasses import dataclass

import torch
from torch import nn


class SceneEncoder(nn.Module):
    def __init__(self, width, channels=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, channels),
        )

    def forward(self, x):
        return self.net(x)


def splits(batch, size):
    # Every mixed example takes the same locations from a second normal image.
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    cut = torch.randint(1, size, (batch, 1, 1))
    return torch.where(torch.rand(batch, 1, 1) < 0.5, y < cut, x < cut)


def exchange(x, mask):
    return torch.where(mask[..., None], x.roll(1, 0), x)


def loss(values, mask):
    # A useful measurement changes more after breaking the association.
    centered = values - values.mean(0)
    parts = (centered * mask[..., None]).sum((1, 2))
    total = centered.sum((1, 2))
    # Compare identical spatial subsets in each pair.
    broken = total - parts + (centered.roll(1, 0) * mask[..., None]).sum((1, 2))
    fraction = (total.square().mean(0) + 0.001) / (broken.square().mean(0) + 0.001)
    z = centered.flatten(0, 2)
    cov = z.T @ z / len(z)
    return fraction.mean() + 0.1 * (cov - torch.eye(len(cov))).square().sum() / len(cov)


@dataclass
class SceneBalance:
    net: SceneEncoder
    mean: torch.Tensor
    scale: torch.Tensor
    reference: torch.Tensor
    deviation: torch.Tensor

    def inputs(self, x):
        h, w = x.shape[1:3]
        coords = torch.stack(
            torch.meshgrid(
                torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
            ),
            -1,
        )
        return torch.cat(
            [
                x / 64 - 1,
                ((x - self.mean) / self.scale).clamp(-8, 8),
                coords.expand(len(x), -1, -1, -1),
            ],
            -1,
        )

    @classmethod
    def learn(cls, train, seed, *, shuffled=False, augment=False, steps=600):
        torch.manual_seed(seed)
        x = torch.as_tensor(train, dtype=torch.float32)
        net = SceneEncoder(x.shape[-1] * 2 + 2)
        result = cls(net, x.mean(0), x.std(0).clamp_min(4), None, None)
        data = result.inputs(x)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            ids = torch.randint(len(x), (24,))
            batch = data[ids]
            if augment:
                rng = torch.Generator().manual_seed(seed * 10000 + step)
                delta = torch.rand((len(batch), 1, 1, 1), generator=rng)
                bright = torch.rand((len(batch), 1, 1, 1), generator=rng)
                batch = result.inputs(
                    exposure(shift(x[ids], delta * 0.15), 16 * bright - 8)
                )
            first = splits(len(batch), x.shape[1])
            if shuffled:
                batch = exchange(batch, first)
            values = net(batch + torch.randn_like(batch) * 0.025)
            objective = loss(values, splits(len(batch), x.shape[1]))
            opt.zero_grad()
            objective.backward()
            opt.step()
        with torch.no_grad():
            values = net.eval()(data)
            result.reference = values.mean(0)
            result.deviation = values.sum((1, 2)).std(0).clamp_min(0.01)
        return result

    @torch.no_grad()
    def measure(self, x):
        values = self.net(self.inputs(torch.as_tensor(x, dtype=torch.float32)))
        contribution = (values - self.reference) / self.deviation
        total = contribution.sum((1, 2))
        return total.square().mean(-1), (contribution * total[:, None, None]).mean(-1)


def shift(x, delta):
    """Translate by a fraction of a cell with replicated boundaries."""
    y = torch.roll(x, 1, 2)
    y[:, :, 0] = x[:, :, 0]
    return (1 - delta) * x + delta * y


def exposure(x, delta):
    result = x.clone()
    result[..., :3] += delta
    return result


@dataclass
class ConditionalGrid:
    """Linear prediction of each location using all other locations."""

    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def learn(cls, train, ridge=1.0):
        x = torch.as_tensor(train, dtype=torch.float64)
        center = x.mean(0)
        scale = x.std(0).clamp_min(4)
        z = ((x - center) / scale).flatten(1)
        n, width = z.shape
        identity = torch.eye(width, dtype=z.dtype)
        # Ridge precision using the smaller sample-space covariance.
        precision = identity - z.T @ torch.linalg.solve(
            z @ z.T + ridge * n * torch.eye(n, dtype=z.dtype), z
        )
        channels = x.shape[-1]
        blocks = precision.view(-1, channels, width)
        diagonal = (
            blocks.view(len(blocks), channels, -1, channels)
            .diagonal(dim1=0, dim2=2)
            .permute(2, 0, 1)
        )
        residual = torch.linalg.solve(diagonal, blocks).reshape(width, width)
        weights = (identity - residual).float()
        idx = torch.arange(width) // channels
        weights[idx[:, None] == idx] = 0
        return cls(center.float(), scale.float(), weights)

    def predict(self, x):
        z = (torch.as_tensor(x) - self.center) / self.scale
        return (z.flatten(1) @ self.weights.T).view_as(z)

    def measure(self, x):
        z = (torch.as_tensor(x) - self.center) / self.scale
        field = (z - self.predict(x)).square().mean(-1)
        return field.flatten(1).amax(1), field
