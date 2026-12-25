"""Learn where an object can occur and what pixels move with its landmark."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .landmark_targets import correspondence


class CenterColor(nn.Module):
    """Distinguish colors near learned landmarks from uniformly sampled pixels."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    @classmethod
    def learn(cls, images, points, radius, seed):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = cls()
        data = []
        h, w = images[0].shape[:2]
        for im, p in zip(images, points, strict=True):
            pos = (
                p[rng.integers(len(p), size=1024)]
                + rng.normal(size=(1024, 2)) * radius * 0.45
            )
            x, y = np.int32(pos.clip([0, 0], [w - 1, h - 1])).T
            data.append(
                np.stack(
                    [
                        im[rng.integers(h, size=1024), rng.integers(w, size=1024)],
                        im[y, x],
                    ]
                )
            )
        samples = (
            torch.tensor(np.concatenate(data, axis=1), dtype=torch.float32) / 127.5 - 1
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(250):
            x = samples[:, torch.randint(samples.shape[1], (1024,))]
            pred = model.net(x)[:, :, 0]
            loss = (F.softplus(-pred[1]) + F.softplus(pred[0])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def scores(self, colors):
        x = torch.tensor(colors, dtype=torch.float32) / 127.5 - 1
        return self.net(x).squeeze(-1).sigmoid().numpy()

    def table(self):
        levels = np.arange(4, 256, 8, dtype="uint8")
        return self.scores(
            np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1)
        ).reshape(-1)


def field(table, image):
    b, g, r = cv.split(image)
    return table[(np.uint16(b >> 3) * 32 + (g >> 3)) * 32 + (r >> 3)]


def partition(field, points):
    """Find a level separating the centers while retaining their observed motion."""
    x, y = np.median(points, axis=0).astype(int).T
    u, v = points.astype(int).transpose(2, 0, 1)
    best = None
    quality = 0.9
    for level in np.arange(0.1, 0.91, 0.025):
        _, labels = cv.connectedComponents(np.uint8(field > level))
        ids = labels[y, x]
        if not np.all(ids) or len(np.unique(ids)) < len(ids):
            continue
        hit = (labels[v, u] == ids[None]).mean(0)
        score = hit.mean() - hit.std()
        if score > quality:
            idx = np.zeros(labels.max() + 1, "int32")
            idx[ids] = np.arange(1, len(ids) + 1)
            best = idx[labels]
            quality = score
    return best


def measure(zones, foreground, count):
    return np.bincount(zones[foreground], minlength=count + 1)[1:]


def choose_level(areas, sizes):
    """Require a compact, stable amount of foreground in every region."""
    typical = np.median(areas, axis=0)
    fraction = typical / sizes
    variation = np.quantile(np.abs(areas / typical.clip(1) - 1), 0.95, axis=0).max(1)
    valid = ((fraction >= 0.01) & (fraction <= 0.5)).all(1) & (variation < 0.25)
    if not valid.any():
        return None
    # Prefer broad coverage among levels with comparable stability.
    return int(np.flatnonzero(valid & (variation <= variation[valid].min() + 0.03))[0])


@dataclass
class LandmarkSupport:
    zones: np.ndarray
    table: np.ndarray
    level: float
    typical: np.ndarray
    context: np.ndarray | None = None

    @classmethod
    def learn(cls, inventory, train, seed):
        if not inventory.fixed:
            return None
        return cls.fit(
            train,
            [inventory.model.locate(im) for im in train],
            inventory.threshold,
            inventory.radius,
            seed,
        )

    @classmethod
    def fit(cls, train, observations, threshold, radius, seed):
        chosen = [
            i for i, (_, s) in enumerate(observations) if s[-2] >= threshold > s[-1]
        ]
        if len(chosen) < max(8, len(train) * 0.8):
            return None
        images = train[chosen]
        points = correspondence(np.stack([observations[i][0][:-1] for i in chosen]))
        # The temporal median suppresses moving objects. The same color
        # objective now learns their surroundings instead of their surfaces.
        bg = np.median(images[:: max(1, len(images) // 55)], axis=0).astype("uint8")
        context = CenterColor.learn([bg] * len(points), points, radius, seed)
        zones = partition(context.scores(bg), points)
        if zones is None:
            return None
        table = CenterColor.learn(images, points, radius, seed).table()
        levels = np.array([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
        sizes = np.bincount(zones.ravel())[1:]
        areas = []
        for im in images[::3]:
            f = field(table, im)
            areas.append([measure(zones, f > t, len(sizes)) for t in levels])
        areas = np.stack(areas)
        i = choose_level(areas, sizes)
        if i is None:
            return None
        return cls(
            zones,
            table,
            float(levels[i]),
            np.median(areas[:, i], axis=0),
            context.table(),
        )

    def observe(self, image):
        foreground = field(self.table, image) > self.level
        return foreground, measure(
            self.zones, foreground, len(self.typical)
        ) / self.typical

    def predict(self, image):
        foreground, ratio = self.observe(image)
        missing = ratio < 0.5
        extra = ratio > 1.5
        mask = np.r_[False, missing][self.zones] | (
            np.r_[False, extra][self.zones] & foreground
        )
        return mask, int(missing.sum()), int(extra.sum())

    def vacant(self, image, missing):
        """Follow displaced boundaries only for confidently empty regions."""
        base = np.r_[False, missing][self.zones]
        if self.context is None or not missing.any():
            return base
        return follow(field(self.context, image), self.zones, missing)


def follow(response, zones, missing):
    """Match connected interiors to learned slots by intersection over union."""
    area = np.bincount(zones.ravel())[1:]
    k = len(area)
    chosen = np.flatnonzero(missing)
    quality = np.full(k, 0.7)
    masks = {i: zones == i + 1 for i in chosen}
    for level in np.arange(0.1, 0.601, 0.05):
        n, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(response > level)
        )
        overlap = np.bincount(
            (zones * n + labels).ravel(), minlength=(k + 1) * n
        ).reshape(k + 1, n)[1:]
        overlap[:, 0] = 0
        ids = np.argmax(overlap, 1)
        hits = overlap[np.arange(k), ids]
        iou = hits / (area + stats[ids, -1] - hits)
        for i in chosen:
            if iou[i] > quality[i]:
                masks[i] = labels == ids[i]
                quality[i] = iou[i]
    combined = np.logical_or.reduce(list(masks.values()))
    return cv.dilate(combined.astype("uint8"), np.ones((3, 3), "uint8")) > 0
