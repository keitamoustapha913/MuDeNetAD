"""Learn dense appearance compatibility by contrasting genuine and shuffled cells."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def cells(image):
    h, w = image.shape[:2]
    grid = (round(w / 12), round(h / 12))
    color = image.astype("f") / 255
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    detail = gray - cv.blur(gray, (5, 5))

    def pool(x):
        return cv.resize(x, grid, interpolation=cv.INTER_AREA)

    mean = pool(color)
    std = np.sqrt(np.maximum(pool(color**2) - mean**2, 0))
    return np.dstack([mean, std, pool(abs(detail)), pool(np.maximum(detail, 0))])


def neighborhood(x):
    """Sample disjoint cells at two distances. The query itself is hidden."""
    h, w = x.shape[1:3]
    padded = F.pad(x.permute(0, 3, 1, 2), (6, 6, 6, 6)).permute(0, 2, 3, 1)
    return torch.cat(
        [
            padded[:, 6 + i : 6 + i + h, 6 + j : 6 + j + w]
            for d in (2, 6)
            for i, j in [(0, d), (0, -d), (d, 0), (-d, 0)]
        ],
        dim=-1,
    )


class Compatibility(nn.Module):
    def __init__(self, mean, std, grid):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.position = nn.Embedding(grid, 16)
        self.score = nn.Sequential(
            nn.Linear(16 + 9 * len(mean), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, query, site, context):
        return self.score(torch.cat([query, self.position(site), context], -1)).squeeze(
            -1
        )

    @classmethod
    def fit(cls, data, seed, contextual=True, steps=450):
        x = torch.tensor(data, dtype=torch.float32)
        mean = x.mean((0, 1, 2))
        std = x.std((0, 1, 2), unbiased=False).clamp_min(0.005)
        x = (x - mean) / std
        n, h, w, c = x.shape
        grid = h * w
        nearby = neighborhood(x).reshape(-1, 8 * c)
        flat = x.reshape(-1, c)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(mean, std, grid)
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):
                i = torch.randint(n * grid, (768,))
                j = torch.randint(n * grid, (768,))
                site = i % grid
                # Half of the substitutions keep position and break context alone.
                j[::2] = (j[::2] // grid) * grid + site[::2]
                z = nearby[i] if contextual else torch.zeros_like(nearby[i])
                good = model(flat[i], site, z)
                bad = model(flat[j], site, z)
                loss = (F.softplus(good) + F.softplus(-bad)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.contextual = contextual
        return model.eval()

    @torch.no_grad()
    def maps(self, data):
        out = []
        for batch in torch.as_tensor(data, dtype=torch.float32).split(16):
            x = (batch - self.mean) / self.std
            n, h, w = x.shape[:3]
            nearby = neighborhood(x)
            if not self.contextual:
                nearby.zero_()
            site = torch.arange(h * w).view(1, h, w).expand(n, h, w)
            out.append(self(x, site, nearby).numpy())
        return np.concatenate(out)


def calibrated(valid, query):
    """Use a pooled scale floor and validate the peak after local centering."""
    center = np.median(valid, axis=0)
    scale = np.median(abs(valid - center), axis=0)
    scale = np.maximum(scale, max(float(np.median(scale)), 0.05))

    def smooth(x):
        return np.stack(
            [cv.GaussianBlur(row, (3, 3), 0.8) for row in (x - center) / scale]
        )

    limit = smooth(valid).max()
    return smooth(query), float(limit)
