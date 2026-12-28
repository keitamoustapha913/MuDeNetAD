"""Decode the expected and observed paths of an altered component end."""

import torch
from torch import nn
from torch.nn import functional as F


def bend(images, pivot, angle, end, erase):
    """Rotate the distal segment and label the two paths, leaving the gap clear."""
    y, t = torch.meshgrid(
        torch.arange(-14, 15, dtype=torch.float32),
        torch.arange(57, dtype=torch.float32),
        indexing="ij",
    )
    dx = t - pivot
    along = dx * angle.cos() + y * angle.sin()
    across = y * angle.cos() - dx * angle.sin()
    keep = (along > 0) & (along + pivot <= end)
    grid = torch.stack([(along + pivot - 28) / 28, across / 14], 3)
    rotated = F.grid_sample(images, grid, padding_mode="border", align_corners=True)
    original = (dx > 0) & (y.abs() <= 4)
    clean = torch.where(original[:, None], images.roll(10, 2), images)
    changed = torch.where((keep & (across.abs() < 4) & ~erase)[:, None], rotated, clean)
    expected = (dx > 0) & (t <= end) & (y.abs() <= 2)
    observed = keep & (across.abs() <= 2.3) & ~erase
    return changed, (expected | observed).float()


def simulate(images):
    size = (len(images), 1, 1)
    pivot = 20 + torch.rand(size) * 19
    angle = (0.18 + torch.rand(size) * 1.25) * torch.randn(size).sign()
    end = 52 + torch.rand(size) * 3
    return bend(images, pivot, angle, end, torch.rand(size) < 0.4)


class PathDecoder(nn.Module):
    """Keep local image coordinates alongside appearance in the aligned crop."""

    def __init__(self):
        super().__init__()
        y, t = torch.meshgrid(
            torch.linspace(-1, 1, 29), torch.linspace(-1, 1, 57), indexing="ij"
        )
        self.register_buffer("position", torch.stack([y, t])[None])
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )

    def forward(self, x):
        logits = self.net(torch.cat([x, self.position.expand(len(x), -1, -1, -1)], 1))
        return F.interpolate(logits, size=(29, 57), mode="bilinear", align_corners=True)

    @classmethod
    def fit(cls, data, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            strength = data[:, 0, 13:16, 26:49].mean((1, 2))
            data = data[strength > strength.quantile(0.6)]
            if not len(data):
                return None
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(600):
                batch = data[torch.randint(len(data), (32,))]
                if torch.rand(()) > 0.5:
                    batch = batch.flip(2)
                x, y = simulate(batch)
                loss = F.binary_cross_entropy_with_logits(net(x).view_as(y), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            return net.eval()
