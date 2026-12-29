"""Learn the normal lower tail of local brightness for each discovered material."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch

from .site_material_reconstruction import interiors


def brightness(image):
    return cv.blur(image.astype("f"), (17, 17))[2::4, 2::4].max(2)


def lower_tail(field, region):
    values = field[region]
    count = max(1, len(values) // 100)
    return float(np.partition(values, count - 1)[:count].mean())


def features(a, limit):
    low = a.max(2).astype("f")
    feat = [low / (limit + 1), np.ptp(a, axis=2) / 64]
    for n in (5, 11, 17, 31):
        feat.append(cv.blur(low, (n, n)) / (limit + 1))
    return np.dstack(feat).clip(0, 5).astype("f") - 1


@torch.random.fork_rng(devices=[])
def train_boundary(tr, parts, seed):
    rng = np.random.default_rng(seed)
    sites = [np.argwhere(r) for r, limit in parts]
    data = []
    for _ in range(512):
        j = rng.integers(len(parts))
        _, limit = parts[j]
        y, x = sites[j][rng.integers(len(sites[j]))] * 4 + 2
        a = cv.getRectSubPix(tr[rng.integers(len(tr))], (80, 80), (int(x), int(y)))
        mask = np.zeros(a.shape[:2], "B")
        if rng.random() < 0.8:
            cv.ellipse(
                mask,
                tuple(map(int, rng.integers(30, 51, 2))),
                tuple(map(int, rng.integers(7, 22, 2))),
                int(rng.integers(180)),
                0,
                360,
                1,
                -1,
            )
            color = limit * rng.uniform(0.55, 1.05) * rng.uniform(0.6, 1, 3)
            alpha = cv.GaussianBlur(mask.astype("f"), (7, 7), rng.uniform(0.5, 2))[
                ..., None
            ]
            a = np.clip(
                a + (color + rng.normal(0, 4, a.shape) - a) * alpha, 0, 255
            ).astype("B")
        data.append(np.dstack([features(a, limit), mask]))
    data = torch.tensor(np.stack(data), dtype=torch.float32).permute(0, 3, 1, 2)
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv2d(6, 10, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(10, 10, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(10, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(250):
        b = data[torch.randint(len(data), (12,))]
        loss = nn.functional.binary_cross_entropy_with_logits(net(b[:, :6]), b[:, 6:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class DarkFraction:
    parts: list
    net: torch.nn.Module | None

    @classmethod
    def learn(cls, materials, train, validation, seed, mode):
        if mode not in ("direct", "learned"):
            raise ValueError("Unknown dark fraction method")
        if not len(train):
            return None
        regions = list(interiors(materials, brightness(train[0]).shape))
        if not regions:
            return None
        limits = np.full(len(regions), np.inf)
        for image in chain(train, validation):
            field = brightness(image)
            limits = np.minimum(limits, [lower_tail(field, r) for r in regions])
        parts = [(r, float(v)) for r, v in zip(regions, limits, strict=True) if v > 0]
        if not parts:
            return None
        net = train_boundary(train, parts, seed) if mode == "learned" else None
        return cls(parts, net)

    @torch.no_grad()
    def predict(self, image, prior):
        if prior.any():
            return prior
        field = brightness(image)
        out = np.zeros_like(prior)
        for region, limit in self.parts:
            if lower_tail(field, region) >= limit:
                continue
            inside = (
                cv.resize(
                    region.astype("B"),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            if self.net is None:
                mask = image.max(2) < 1.2 * limit
            else:
                x = torch.from_numpy(features(image, limit)).permute(2, 0, 1)[None]
                mask = self.net(x)[0, 0].numpy() > 0
            out |= mask & inside
        return out
