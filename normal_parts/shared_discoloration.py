"""Learn color departures conditional on a recognized component and its context."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_orientation as orientation
from .shared_placements import locate
from .shared_variants import register


def opponent(x):
    return np.stack([x[..., 2] - x[..., 1], x[..., 1] - x[..., 0], x.mean(-1)], -1)


def moments(images, masks):
    values = opponent(images)
    weights = masks[..., None]
    count = np.maximum(weights.sum(0), 1)
    mean = (values * weights).sum(0) / count
    deviation = np.sqrt((((values - mean) ** 2) * weights).sum(0) / count)
    return mean, deviation


def features(image, region, mean, sd):
    def average(x, r):
        return cv.blur((x * region[..., None]).astype("f"), (r, r)) / (
            cv.blur(region.astype("f"), (r, r))[:, :, None] + 0.01
        )

    d = opponent(image) - mean
    floor = np.array([6, 8, 15])
    return np.concatenate(
        [average(d, r) / (average(sd, r) + floor) for r in [3, 9]]
        + [average(d, 5) / floor],
        2,
    ).astype("f")


def train(images, regions, labels, references, seed):
    rng = np.random.default_rng(seed)
    xx = []
    yy = []
    for im, region, g in zip(images, regions, labels, strict=True):
        for k in range(3):
            dirty = im
            if k:
                color = rng.normal(size=3)
                color = color / np.linalg.norm(color) * rng.uniform(25, 135)
                dirty = np.clip(im + color, 0, 255).astype("f")
            z = features(dirty, region, *references[g])[region]
            xx.append(z[rng.integers(len(z), size=128 if k else 256)])
            yy.extend([float(k > 0)] * len(xx[-1]))
    tx = torch.tensor(np.vstack(xx))
    ty = torch.tensor(yy)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(400):
            ids = torch.randint(len(tx), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(tx[ids]).flatten(), ty[ids]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Discoloration:
    parts: orientation.placements.Placements
    refs: list
    net: nn.Module
    chroma: float
    limits: np.ndarray

    @classmethod
    def learn(cls, parts, images, valid, seed):
        if parts is None:
            return None
        x = np.stack([register(im)[0] for im in images])
        regions = np.stack([parts.surrounding(im) > 0 for im in x])
        if not regions.any((1, 2)).all():
            return None
        labels = parts.model.labels
        refs = [
            moments(x[labels == g], regions[labels == g]) for g in np.unique(labels)
        ]
        net = train(x, regions, labels, refs, seed)
        model = cls(parts, refs, net, np.inf, np.zeros(2))
        for im in [*x, *(register(v)[0] for v in valid)]:
            model.chroma = min(model.chroma, model.saturation(im))
            g = parts.model.scores(im)[2]
            maps = model.maps(im, parts.surrounding(im) > 0, g)
            model.limits = np.maximum(
                model.limits, [(maps[0] > 1.5).sum(), (maps[1] > 0.8).sum()]
            )
        return model

    def saturation(self, x):
        return np.median(np.ptp(x[self.parts.model.context], axis=1))

    @torch.no_grad()
    def maps(self, x, region, g):
        inputs = features(x, region, *self.refs[g])
        learned = np.zeros(region.shape, "f")
        learned[region] = (
            self.net(torch.tensor(inputs[region])).flatten().sigmoid().numpy()
        )
        return np.linalg.norm(inputs[:, :, :2], axis=2) * region, learned

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "distance", "network", "complete"), prior)
        x, shift = register(image)
        model = self.parts.model
        g, n, t, d, e = model.scores(x)
        if (
            n != t
            or e > model.local_limit
            or (g != t and d <= model.limit)
            or self.saturation(x) < 0.8 * self.chroma
        ):
            return result
        pos, score = locate(self.parts.net, x)
        if (
            (score <= 0).any()
            or (pos < self.parts.low).any()
            or (pos > self.parts.high).any()
        ):
            return result
        region = self.parts.surrounding(x) > 0

        def restore(mask):
            return (
                cv.resize(
                    np.roll(mask.astype("B"), -np.array(shift), axis=(0, 1)),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )

        for key, z, limit, high, low in zip(
            ("distance", "network"),
            self.maps(x, region, t),
            self.limits,
            (1.5, 0.8),
            (1.3, 0.5),
            strict=True,
        ):
            if (z > high).sum() <= limit:
                continue
            _, labels, stats, _ = cv.connectedComponentsWithStats((z > low).astype("B"))
            mask = (stats[:, 4] >= limit * 0.25)[labels] & (labels > 0)
            if mask.any():
                result[key] = restore(mask)
        if result["network"] is not prior:
            outside = prior & ~restore(cv.dilate(self.parts.body, np.ones((5, 5), "B")))
            result["complete"] = result["network"] | outside
        return result


@dataclass
class Inspector:
    base: orientation.Inspector
    discoloration: Discoloration | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = orientation.Inspector.learn(sources, images, valid, seed)
        return cls(base, Discoloration.learn(base.base.placements, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.discoloration is None
            else self.discoloration.options(image, prior)["complete"]
        )
