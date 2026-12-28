"""Estimate local concentrations of rare colors from healthy images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def indices(image):
    b, g, r = cv.split(image.astype(np.int32) >> 3)
    return b * 1024 + g * 32 + r


def histogram(train):
    counts = np.zeros(32768, "f")
    for image in train:
        counts += np.bincount(indices(image).ravel(), minlength=len(counts))
    return counts


def estimate(counts, seed):
    """Fit log counts, balancing the full color cube and observed colors."""
    colors = torch.cartesian_prod(*[torch.arange(32.0)] * 3) / 15.5 - 1
    target = torch.from_numpy(np.log1p(counts))
    seen = torch.where(target > 0)[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(600):
            batch = torch.cat(
                (
                    torch.randint(len(colors), (512,)),
                    seen[torch.randint(len(seen), (512,))],
                )
            )
            loss = (net(colors[batch]).flatten() - target[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return net(colors).flatten().numpy()


def concentration(rare):
    return cv.boxFilter(rare.astype("B"), cv.CV_32F, (9, 9), normalize=False)


def outline(field, limit):
    hot = field > limit
    if not hot.any():
        return hot
    grow = (field >= max(2, 0.3 * limit)) | hot
    _, labels = cv.connectedComponents(grow.astype("B"))
    return np.isin(labels, np.unique(labels[hot]))


@dataclass
class ColorDensity:
    tables: dict
    limits: dict

    @classmethod
    def learn(cls, train, validation, seed):
        counts = histogram(train)
        learned = estimate(counts, seed)
        tables = {
            "unseen": counts == 0,
            **{f"density{q}": learned < q for q in (1, 2, 3, 4)},
        }
        limits = dict.fromkeys(tables, 0.0)
        for image in validation:
            ids = indices(image)
            for name, table in tables.items():
                limits[name] = max(limits[name], float(concentration(table[ids]).max()))
        return cls(tables, limits)

    def options(self, image):
        ids = indices(image)
        return {
            name: outline(concentration(table[ids]), self.limits[name])
            for name, table in self.tables.items()
        }


@dataclass
class UnseenColor:
    table: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, validation):
        table = histogram(train) == 0
        limit = max(
            float(concentration(table[indices(image)]).max()) for image in validation
        )
        return cls(table, limit)

    def predict(self, image, prior):
        if prior.any():
            return prior
        field = concentration(self.table[indices(image)])
        if field.max() <= 2 * self.limit:
            return prior
        return outline(field, self.limit)
