"""Learn a color anomaly score by discriminating normal colors from noisy copies."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def indices(image):
    a, b, c = cv.split(cv.blur(image, (5, 5)) >> 2)
    return (a.astype(np.int32) * 64 + b) * 64 + c


def fit_table(freq, seed, weighted, steps):
    torch.manual_seed(seed)
    colors = (
        torch.tensor(
            np.stack(np.unravel_index(np.arange(len(freq)), (64,) * 3), 1),
            dtype=torch.float32,
        )
        / 32
        - 1
    )
    if weighted:
        weights = torch.tensor(freq, dtype=torch.float).sqrt()
        normal = colors[torch.multinomial(weights, 100000, replacement=True)]
    else:
        normal = colors[freq > 0]
    net = nn.Sequential(
        nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(steps):
        x = normal[torch.randint(len(normal), (512,))]
        noise = torch.randn_like(x) * torch.rand((len(x), 1)) * 0.6
        z = (x + noise).clamp(-1, 1)
        loss = nn.functional.softplus(torch.cat([net(x), -net(z)])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(colors).numpy().ravel()


@dataclass
class ColorCorruption:
    table: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, val, seed, *, weighted=True, steps=1200):
        if not len(train) or not len(val):
            raise ValueError("Both normal splits are required")
        freq = np.zeros(64**3, np.int64)
        for im in train:
            freq += np.bincount(indices(im).ravel(), minlength=len(freq))
        with torch.random.fork_rng(devices=[]):
            table = fit_table(freq, seed, weighted, steps)
        model = cls(table, 0.0)
        model.limit = max(float(model.scores(im).max()) for im in val)
        return model

    def scores(self, image):
        return cv.blur(self.table[indices(image)], (9, 9))

    def predict(self, image):
        scores = self.scores(image)
        _, labels = cv.connectedComponents(np.uint8(scores > min(0, self.limit)))
        keep = np.unique(labels[scores > self.limit])
        return np.isin(labels, keep[keep != 0])
