"""Learn a stable amount of movable material per automatically discovered site."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_set import partition


def bins(image):
    b, g, r = cv.split(image >> 5)
    return b.astype(int) * 64 + g * 8 + r


def histogram(image, labels):
    index = bins(image) + (labels - 1) * 512
    return (
        np.bincount(index.ravel(), minlength=int(labels.max()) * 512)
        .reshape(-1, 512)
        .astype("f")
    )


def fit(samples, background, seed, *, stable=True, suppress=True, steps=400):
    """Reward consistent healthy occupancy and little response to a temporal median."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        colors = torch.cartesian_prod(*[torch.linspace(-1, 1, 8)] * 3)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        x = torch.from_numpy(samples)
        bg = torch.from_numpy(background)
        for _ in range(steps):
            p = net(colors).flatten().softmax(0)
            counts = x[torch.randint(len(x), (24,))] @ p
            mean = counts.mean(0).clamp(min=1e-4)
            loss = (
                stable * ((counts / mean - 1) ** 2).mean()
                + suppress * ((bg @ p / mean) ** 2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return p.detach().numpy()


@dataclass
class StableMass:
    labels: np.ndarray
    outside: np.ndarray
    weights: np.ndarray
    typical: np.ndarray
    threshold: float

    @classmethod
    def learn(cls, images, centers, seed, **kwargs):
        labels, outside = partition(images.shape[1:3], centers)
        samples = np.stack([histogram(im, labels) for im in images])
        background = histogram(np.median(images[::8], axis=0).astype("B"), labels)
        return cls.from_counts(labels, outside, samples, background, seed, **kwargs)

    @classmethod
    def from_counts(cls, labels, outside, samples, background, seed, **kwargs):
        weights = fit(samples, background, seed, **kwargs)
        typical = np.median(samples @ weights, axis=0).clip(0.0001)
        mass = samples.mean((0, 1)) * weights
        order = np.argsort(-weights)
        index = np.searchsorted(np.cumsum(mass[order]), 0.95 * mass.sum())
        return cls(labels, outside, weights, typical, float(weights[order[index]]))

    def predict(self, image):
        values = self.weights[bins(image)]
        mass = np.bincount(self.labels.ravel(), weights=values.ravel())[1:]
        ratios = mass / self.typical
        missing = (ratios < 0.5)[self.labels - 1]
        extra = (ratios > 1.5)[self.labels - 1]
        return (missing & ~self.outside) | (extra & (values >= self.threshold))
