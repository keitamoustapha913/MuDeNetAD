"""Learn the expected location of a missing landmark on a mobile component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .mobile_extent import locate
from .mobile_glare import strips


def endpoints(model, im):
    row = []
    for a, g in strips(model, im):
        center = len(g) // 2
        n = 2 * model.radius
        row.append(
            (
                a.shape[1],
                g[center, 0],
                g[center, -1],
                np.stack([a[:, :n], a[:, ::-1][:, :n]]),
            )
        )
    return sorted(row, key=lambda item: item[0])


def core(views, radius):
    c = views.shape[-2] // 2
    half = round(0.65 * radius)
    return views[..., c - half : c + half + 1, :c]


def arrange(a):
    pad = a.shape[1] // 2
    return a if a[0, :, :pad].mean() > a[1, :, :pad].mean() else a[::-1]


def train_net(views, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(views.copy()).float() / 128 - 1
        model = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 5, 2, 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(12, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(140):
            a = x[torch.randint(len(x), (32,))]
            a = a + torch.randn(32, 1, 1, 1) * 0.15
            score = model(a.flatten(0, 1)[:, None]).view(-1, 2)
            loss = nn.functional.softplus(score[:, 1] - score[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


def footprint(views, tolerance):
    """Estimate the distinct end's length from the median contrast of both ends."""
    first, second = np.median(views, axis=0)
    contrast = (first - second).mean(0)
    profile = cv.normalize(contrast, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    active = np.flatnonzero(cv.threshold(profile, 0, 1, cv.THRESH_OTSU)[1].ravel())
    if not len(active):
        raise ValueError("No contrasting endpoint")
    return (int(np.ptp(active)) + 1) / 2 + round(tolerance)


def project(size, ends, index, missing, radius, half_length, mode):
    a, b = ends[index], ends[1 - index]
    direction = (a - b) / np.linalg.norm(a - b)
    offset = missing - half_length
    center = a + offset * direction
    mask = np.zeros(size, "B")
    if mode == "circle":
        cv.circle(mask, tuple(np.rint(center).astype(int)), radius, 1, -1)
    else:
        half = radius if mode == "square" else half_length
        side = direction[::-1] * [-1, 1]
        corners = [
            center + i * direction * half + j * side * radius
            for i in [-1, 1]
            for j in [-1, 1]
        ]
        cv.fillConvexPoly(mask, cv.convexHull(np.int32(np.rint(corners))), 1)
    return mask > 0


@dataclass
class MobileTip:
    expected: np.ndarray
    tolerance: float
    radius: int
    half_length: float
    net: object
    limit: float = 0.0

    @classmethod
    def fit(cls, rows, radius, seed):
        pairs = [row for row in rows if len(row) == 2]
        if len(pairs) < 8:
            raise ValueError("Too few paired components")
        lengths = np.array([[v[0] for v in row] for row in pairs])
        expected = np.median(lengths, 0)
        error = abs(lengths - expected).max(1)
        tolerance = float(np.percentile(error, 95))
        views = np.stack(
            [
                arrange(a)
                for row, d in zip(pairs, error, strict=True)
                if d < 0.4 * radius
                for n, x, y, a in row
            ]
        )
        return cls(
            expected,
            tolerance,
            radius,
            footprint(views, tolerance),
            train_net(core(views, radius), seed),
        )

    def evidence(self, row, points):
        if len(row) != 2:
            return []
        distances = []
        for n, a, b, _ in row:
            distances.append(
                float(
                    np.linalg.norm(
                        points[:2, None, :2] - np.array([a, b]), axis=2
                    ).min()
                )
            )
        return distances

    def calibrate(self, records):
        values = [v for row, points in records for v in self.evidence(row, points)]
        if not values:
            raise ValueError("Missing validation landmarks")
        self.limit = max(values)

    @torch.no_grad()
    def measure(self, row, points, size):
        distances = self.evidence(row, points)
        if not distances:
            return [], {}
        i = int(np.argmax(distances))
        _, a, b, views = row[i]
        diff = self.expected - np.array([part[0] for part in row])
        stats = [distances[i], float(diff[i]), float(abs(diff[1 - i]))]
        if distances[i] <= self.limit:
            return stats, {}
        x = core(views, self.radius)
        logits = self.net(torch.from_numpy(x[:, None]).float() / 128 - 1).flatten()
        j = int(logits.argmax())

        def mask(k, mode="box"):
            return project(
                size, (a, b), k, diff[i], self.radius, self.half_length, mode
            )

        return stats, {
            "box": mask(j),
            "circle": mask(j, "circle"),
            "square": mask(j, "square"),
            "both": mask(0) | mask(1),
            "light": mask(int(x.mean((1, 2)).argmax())),
            "wide": mask(int(views.mean((1, 2)).argmax())),
        }

    def predict(self, model, im, prior):
        if prior.any():
            return prior
        stats, opts = self.measure(
            endpoints(model, im), locate(model.detector, im), prior.shape
        )
        key = choose(stats, self.limit, self.tolerance, self.expected[0], 0)
        return opts.get(key, prior)


def choose(stats, limit, tolerance, short, prior, mode="box"):
    if prior or not stats or mode == "before":
        return None
    distance, missing, partner = stats
    if distance <= limit:
        return None
    if mode == "distance":
        return "box"
    if partner > tolerance or (missing <= tolerance and distance < short):
        return None
    return mode
