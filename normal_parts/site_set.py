"""Learn recurring sites and their movable contents from normal photos."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .landmark_support import field
from .mass_count import classify, fit_counts


def correspond(template, points):
    _, idx = linear_sum_assignment(cdist(template, points))
    return points[idx]


def site_centers(train):
    center = train[0]
    for _ in range(3):
        center = np.median([correspond(center, x) for x in train], axis=0)
    return center


def sites(train, val, radius):
    center = site_centers(train)
    error = np.array(
        [np.linalg.norm(correspond(center, x) - center, axis=1) for x in val]
    )
    return (
        center,
        float(np.mean(error < radius)),
        float(np.mean((error < radius).all(1))),
    )


def partition(shape, centers):
    h, w = shape
    grid = np.stack(np.indices(shape)[::-1], axis=-1).reshape(-1, 2)
    distance = cdist(grid, centers)
    ids = distance.argmin(1)
    spacing = np.median(np.sort(cdist(centers, centers), axis=1)[:, 1])
    limit = 0.5 * spacing
    outside = np.abs(grid - centers[ids]).max(1) > limit
    return (ids + 1).reshape(h, w), outside.reshape(h, w)


def samples(images, contrast=False):
    # Compare changing pixels with a background reconstructed from normal views.
    small = images[:, ::4, ::4]
    background = np.median(small, 0)
    positive = []
    negative = []
    rng = np.random.default_rng(42)
    for im in small:
        diff = np.linalg.norm(im - background, axis=2).ravel()
        ids = np.argpartition(diff, -512)[-512:]
        positive.append(im.reshape(-1, 3)[ids])
        if contrast:
            pool = np.flatnonzero(diff < diff[ids].min())
            negative.append(im.reshape(-1, 3)[rng.choice(pool, len(ids))])
        else:
            negative.append(
                background.reshape(-1, 3)[rng.integers(len(diff), size=len(ids))]
            )
    return np.concatenate(positive), np.concatenate(negative)


def color_table(pair, seed):
    pos, neg = [torch.tensor(x, dtype=torch.float32) / 127.5 - 1 for x in pair]
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(300):
            a, b = torch.randint(len(pos), (2, 512))
            loss = (
                nn.functional.softplus(-net(pos[a])).mean()
                + nn.functional.softplus(net(neg[b])).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        levels = torch.arange(4, 256, 8, dtype=torch.float32)
        colors = torch.cartesian_prod(levels, levels, levels)
        return net(colors / 127.5 - 1).detach().sigmoid().numpy().ravel()


@dataclass
class Occupancy:
    table: np.ndarray
    labels: np.ndarray
    outside: np.ndarray
    typical: np.ndarray
    net: nn.Module

    @classmethod
    def learn(cls, images, centers, seed, contrast=False):
        table = color_table(samples(images, contrast), seed)
        labels, outside = partition(images.shape[1:3], centers)
        mass = np.stack([measure(labels, field(table, x) > 0.5) for x in images])
        typical = np.median(mass, axis=0).clip(1)
        return cls(table, labels, outside, typical, fit_counts(mass / typical, seed))

    def predict(self, image):
        active = field(self.table, image) > 0.5
        ratio = measure(self.labels, active) / self.typical
        counts = classify(self.net, ratio)
        return counts, ratio, self.outline(active, counts)

    def outline(self, active, counts):
        status = counts[self.labels - 1]
        return ((status == 0) & ~self.outside) | ((status > 1) & active)


def measure(labels, active):
    return np.bincount(labels[active], minlength=labels.max() + 1)[1:]


def allowed(expected, count, agreement, shuffled):
    return 0 < expected < count and agreement >= 0.95 and agreement > shuffled
