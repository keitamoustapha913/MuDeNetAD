"""Learn reciprocal partner locations from recurring high-chroma pairs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_interiors


def chroma(image):
    h, w = image.shape[:2]
    x = cv.resize(image, (160, max(1, round(h * 160 / w))), interpolation=cv.INTER_AREA)
    return x.max(2) - x.min(2)


def regions(field, level):
    mask = cv.morphologyEx(
        (field > level).astype("B"), cv.MORPH_OPEN, np.ones((4, 4), "B")
    )
    _, _, stats, centers = cv.connectedComponentsWithStats(mask)
    ids = 1 + np.argsort(-stats[1:, 4])
    return np.c_[centers[ids], stats[ids, 4]]


@dataclass
class PairSpan:
    level: float
    minimum: float
    center: np.ndarray
    scale: float
    network: nn.Module
    tolerance: float

    @classmethod
    def learn(cls, images, valid, seed):
        fields = list(map(chroma, images))
        level = np.median([cv.threshold(f, 0, 255, cv.THRESH_OTSU)[0] for f in fields])
        groups = [regions(f, level) for f in fields]
        if any(len(g) < 2 or g[1, 2] < 0.5 * g[0, 2] for g in groups):
            return None
        small = max((g[2, 2] if len(g) > 2 else 0) for g in groups)
        large = min(g[1, 2] for g in groups)
        if small >= large:
            return None
        pairs = np.stack([g[:2, :2] for g in groups])
        span = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
        scale = np.median(span)
        if scale <= 0 or span.std() > 0.2 * scale:
            return None
        center = pairs.mean((0, 1))
        x = torch.tensor((pairs - center) / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(2, 32),
                nn.Tanh(),
                nn.Linear(32, 32),
                nn.Tanh(),
                nn.Linear(32, 2),
            )
            opt = torch.optim.Adam(net.parameters(), lr=0.01)
            for _ in range(350):
                loss = (
                    (net(nn.functional.normalize(x, dim=-1)) - (x.flip(1) - x))
                    .square()
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(level, (small + large) / 2, center, scale, net.eval(), 0.0)
        calibration = [model.shortfall(p) for p in pairs]
        for image in valid:
            p = model.points(image)
            if len(p) != 2:
                return None
            calibration.append(model.shortfall(p))
        model.tolerance = 2 * max(0.0, max(calibration))
        if model.tolerance >= 0.5:
            return None
        return model

    def points(self, image):
        g = regions(chroma(image), self.level)
        return g[g[:, 2] >= self.minimum, :2]

    @torch.no_grad()
    def shortfall(self, p):
        x = torch.tensor((p - self.center) / self.scale, dtype=torch.float32)
        expected = torch.linalg.vector_norm(
            self.network(nn.functional.normalize(x, dim=-1)), dim=1
        )
        observed = torch.linalg.vector_norm(x[0] - x[1])
        return float(expected.min() - observed)

    def options(self, image, prior):
        p = self.points(image)
        absent = len(p) == 0
        contracted = len(p) == 2 and self.shortfall(p) > self.tolerance
        return {
            "prior": prior,
            "absence": prior | absent,
            "complete": prior | (absent or contracted),
        }


@dataclass
class Inspector:
    base: shared_interiors.Inspector
    pair: PairSpan | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            shared_interiors.Inspector.learn(sources, images, valid, seed),
            PairSpan.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.pair is None else self.pair.options(image, prior)["complete"]
        )
