"""Learn a shared center heatmap from automatically discovered healthy populations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .peak_set import Population, gradient, scan, support

RADIUS = 6


def view(image, pop):
    scale = RADIUS / (2 * pop.radius)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


def teacher(image, pop):
    return scan(gradient(image), pop.radius, pop.count + 3)


def examples(images, pop):
    inputs, targets, points = [], [], []
    for im in images:
        peaks = teacher(im, pop)[: pop.count, 1:]
        x = view(im, pop)
        target = np.zeros_like(x)
        for u, v in np.rint((peaks + 0.5) * RADIUS / (2 * pop.radius) - 0.5).astype(
            int
        ):
            cv.circle(target, (int(u), int(v)), 1, 1, -1)
        inputs.append(x)
        targets.append(target)
        points.append(peaks)
    return np.stack(inputs), np.stack(targets), np.stack(points)


def fit(groups, seed, steps=600):
    if not groups or any(min(x.shape[1:]) < 32 for x, _, _ in groups):
        raise ValueError("Need populations with at least 32 pixels along both axes")
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 12, 5, padding=2),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=2, dilation=2),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=3, dilation=3),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(40.0))
        for step in range(steps):
            x, y, _ = groups[step % len(groups)]
            batch = []
            for j in rng.integers(len(x), size=12):
                h, w = x[j].shape
                r, c = rng.integers([h - 31, w - 31])
                if rng.random() < 0.5:
                    centers = np.argwhere(y[j])
                    if len(centers):
                        r, c = np.clip(
                            centers[rng.integers(len(centers))]
                            - rng.integers(10, 22, 2),
                            0,
                            [h - 32, w - 32],
                        )
                sample = np.stack([a[j, r : r + 32, c : c + 32] for a in (x, y)])
                batch.append(np.rot90(sample, rng.integers(4), axes=(1, 2)))
            data = torch.from_numpy(np.stack(batch).astype("f"))
            logits = model(data[:, :1] / 127.5 - 1)
            loss = criterion(logits[:, :, 8:-8, 8:-8], data[:, 1:, 8:-8, 8:-8])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def proposals(net, image, pop):
    x = view(image, pop)
    score = net(torch.from_numpy(x.astype("f"))[None, None] / 127.5 - 1)[0, 0].numpy()
    rows = []
    for _ in range(pop.count + 3):
        _, val, _, (x, y) = cv.minMaxLoc(score)
        u, v = (np.array([x, y]) + 0.5) * (2 * pop.radius) / RADIUS - 0.5
        rows.append((val, u, v))
        cv.circle(score, (x, y), round(1.6 * RADIUS), -1e9, -1)
    return np.array(rows)


def cutoff(rows, k):
    return 0.5 * (
        np.quantile(rows[:, k - 1, 0], 0.05) + np.quantile(rows[:, k, 0], 0.95)
    )


@dataclass
class PopulationMap:
    population: Population
    boundary: np.ndarray
    positions: np.ndarray | None

    @classmethod
    def learn(cls, shape, pop, points, validation):
        from .site_set import sites

        centers, stable, _ = sites(points, validation[:, : pop.count, 1:], pop.radius)
        return cls(
            pop,
            support(shape, points, 2 * pop.radius),
            centers if stable >= 0.95 else None,
        )

    def mask(self, rows, limit):
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist

        from .peak_set import outline

        active = rows[:, 0] > limit
        if self.positions is None:
            return outline(self.population, self.boundary, rows, active)
        locations = rows[active, 1:]
        costs = cdist(self.positions, locations)
        i, j = linear_sum_assignment(costs)
        valid = costs[i, j] <= 2 * self.population.radius
        missing = np.delete(self.positions, i[valid], axis=0)
        extra = np.delete(locations, j[valid], axis=0)
        result = np.zeros(self.boundary.shape, "B")
        for u, v in np.vstack((missing, extra)):
            cv.circle(result, (round(u), round(v)), 2 * self.population.radius, 1, -1)
        return result > 0


def crops(images, points, pop):
    from .site_correspond import patches

    return np.stack(
        [
            patches(im, p[: pop.count, -2:], 2 * pop.radius)
            for im, p in zip(images, points, strict=True)
        ]
    )


@dataclass
class NeuralInventory:
    mapping: PopulationMap
    detector: nn.Module
    limit: float
    encoder: nn.Module
    bank: np.ndarray
    limits: np.ndarray
    sensitivity: float

    @classmethod
    def learn(
        cls, mapping, detector, encoder, reference, validation, *, complete_only=False
    ):
        from .site_correspond_gate import calibrate

        pop = mapping.population
        rows = np.stack([proposals(detector, im, pop) for im in validation])
        limit = cutoff(rows, pop.count)
        samples = crops(validation, rows, pop)
        if complete_only:
            complete = (rows[:, :, 0] > limit).sum(1) == pop.count
            if not complete.any():
                raise ValueError("No complete validation sets for matching")
            samples = samples[complete]
        bank, limits, rate = calibrate(encoder, reference, samples)
        return cls(mapping, detector, limit, encoder, bank, limits, rate)

    def options(self, image, rows=None):
        """Compare count alone and inventory matching using identical detections."""
        from .site_correspond import compare, embed

        pop = self.mapping.population
        if rows is None:
            rows = proposals(self.detector, image, pop)
        base = self.mapping.mask(rows, self.limit)
        if self.mapping.positions is not None or base.any():
            return base, base
        query = embed(self.encoder, crops([image], [rows], pop))
        alarm = compare(self.bank, query)[0, 1] > self.limits[1]
        return base, self.mapping.boundary if alarm else base
