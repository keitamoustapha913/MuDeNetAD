"""Discriminate soft lighting changes from opaque material on normal views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(tile, mask):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    chroma = np.ptp(tile, axis=2).astype("f")
    blur = cv.GaussianBlur(gray, (0, 0), 1.5)
    gradient = cv.magnitude(cv.Sobel(blur, -1, 1, 0), cv.Sobel(blur, -1, 0, 1))
    depth = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)
    core = depth > 0.3 * depth.max()
    edge = mask & ~core
    if not edge.any():
        edge = mask
    return np.array(
        [
            v
            for part in (core, edge)
            for field in (gray, chroma, abs(blur - gray), gradient)
            for v in np.percentile(field[part], [50, 90])
        ],
        np.float32,
    )


def candidates(image, level):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(gray > level))
    for j in np.flatnonzero(
        (stats[:, 4] > gray.size * 0.001) & (stats[:, 4] < gray.size * 0.05)
    ):
        if j == 0:
            continue
        x, y, w, h, _ = stats[j]
        box = np.s_[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
        mask = labels[box] == j
        yield box, mask, describe(image[box], mask)


def simulate(images, seed, n, *, soft=False):
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 12345)
    side = 112
    y, x = np.mgrid[-56:56, -56:56]
    for _ in range(n):
        im = images[rng.integers(len(images))]
        a, b = rng.integers(np.array(im.shape[:2]) - side + 1)
        tile = im[a : a + side, b : b + side].astype("f")
        angle = rng.uniform(0, np.pi)
        u = x * np.cos(angle) + y * np.sin(angle)
        v = y * np.cos(angle) - x * np.sin(angle)
        radius = np.hypot(u / rng.uniform(10, 38), v / rng.uniform(10, 38))
        radius += cv.resize(
            rng.normal(0, 0.15, (5, 5)).astype("f"),
            (side, side),
            interpolation=cv.INTER_CUBIC,
        )
        mask = radius < 1
        color = rng.uniform(90, 200)
        light = (np.clip(1.4 - radius, 0, 1) * color)[..., None]
        gloss = tile + light
        alpha = cv.GaussianBlur(np.float32(mask), (0, 0), rng.uniform(0.5, 2))[
            ..., None
        ]
        texture = images[rng.integers(len(images)), a : a + side, b : b + side].astype(
            "f"
        )
        material = (
            color
            + rng.normal(0, rng.choice([2, 25]), (1, 1, 3))
            + (texture - texture.mean()) * rng.uniform(0, 1)
        )
        if soft and extra.random() < 0.5:
            alpha = cv.GaussianBlur(np.float32(mask), (0, 0), extra.uniform(2, 10))[
                ..., None
            ]
            material = color + extra.uniform(0, 0.15) * (texture - texture.mean())
        opaque = tile * (1 - alpha) + material * alpha
        for edited in (opaque, gloss):
            yield describe(np.uint8(edited.clip(0, 255)), mask)


class Gloss:
    @classmethod
    def learn(cls, train, val, seed, *, soft=False):
        sample = np.stack(
            [cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in train]
        )
        obj = cls()
        obj.level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        x = torch.tensor(np.stack(list(simulate(train, seed, 1200, soft=soft))))
        obj.mean = x.mean(0)
        obj.std = x.std(0).clamp(min=1e-4)
        x = (x - obj.mean) / obj.std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.shape[1], 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(600):
                idx = torch.randint(len(x), (128,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[idx])[:, 0], (idx % 2).float()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        obj.net = net.eval()
        z = obj.scores(np.stack(list(simulate(val, seed + 1, 300))))
        obj.limit = float(z[::2].max())
        obj.recall = float((z[1::2] > obj.limit).mean())
        return obj

    @torch.no_grad()
    def scores(self, features):
        return (
            self.net((torch.as_tensor(features) - self.mean) / self.std)
            .squeeze(-1)
            .numpy()
        )

    def lights(self, image):
        lights = np.zeros(image.shape[:2], bool)
        for box, mask, f in candidates(image, self.level):
            if self.scores(f) > self.limit:
                lights[box] |= mask
        return lights

    def reject(self, image, prior):
        x, y, w, h = cv.boundingRect(np.uint8(prior))
        box = np.s_[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
        f = describe(image[box], prior[box])
        return f[0] > self.level and self.scores(f) > self.limit

    def predict(self, image, prior):
        if (
            prior.any()
            and 2 * np.count_nonzero(prior & self.lights(image)) > prior.sum()
            and self.reject(image, prior)
        ):
            return np.zeros_like(prior)
        return prior


class GlossInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed, *, soft=False):
        from .spill import SpillInspector

        prior = SpillInspector.learn(train, val, seed)
        return cls(
            prior,
            Gloss.learn(train, val, seed, soft=soft)
            if prior.route == "mobile"
            else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        return self.model.predict(image, prior) if self.model is not None else prior
