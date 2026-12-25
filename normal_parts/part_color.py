"""Recognize normal visible components even when a landmark disappears."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def sample_colors(image, mask, seed):
    pixels = image[mask]
    if not len(pixels):
        raise ValueError("A visible component needs at least one pixel")
    indices = np.random.default_rng(seed).integers(len(pixels), size=1024)
    return pixels[indices].astype("f") / 255


class PartColor(nn.Module):
    """Classify a set of colors independently of pixel order and part orientation."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.classifier = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, pixels):
        return self.encoder((pixels - 0.5) * 4).mean(1)

    @classmethod
    def fit(cls, pixels, seed, steps=400):
        train = torch.as_tensor(pixels, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.008)
            for _ in range(steps):
                x = train[
                    torch.randint(len(train), (64, 1)),
                    torch.randint(train.shape[1], (64, 128)),
                ]
                fraction = torch.rand(64, 1, 1) * 0.8 + 0.2
                substitute = torch.where(
                    torch.rand(64, 1, 1) < 0.5,
                    x.mean(2, keepdims=True),
                    torch.rand(64, 1, 3),
                )
                altered = torch.where(torch.rand(64, 128, 1) < fraction, substitute, x)
                normal, changed = model.classifier(
                    model(torch.cat([x, altered]))
                ).chunk(2)
                loss = F.softplus(normal).mean() + F.softplus(-changed).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def embed(self, pixels):
        batch = torch.as_tensor(pixels, dtype=torch.float32)
        return torch.cat([self(part) for part in batch.split(16)])

    @torch.no_grad()
    def scores(self, pixels, reference):
        features = self.embed(pixels)
        return np.column_stack(
            [
                self.classifier(features).flatten().numpy(),
                cdist(features, reference).min(1),
            ]
        )
