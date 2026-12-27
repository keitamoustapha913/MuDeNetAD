"""Learn normal local color and contrast inside repeated parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_bruise import crops
from .site_crowd import Crowd, locate

Y, X = np.mgrid[:32, :32]
DISTANCE = np.hypot(Y - 15.5, X - 15.5)


def descriptors(image):
    z = cv.cvtColor(image, cv.COLOR_BGR2YCrCb).astype("f")
    channels = [z]
    for width in (3, 7, 15, 31):
        mean = cv.blur(z, (width, width))
        sd = np.sqrt(np.maximum(0, cv.blur(z * z, (width, width)) - mean * mean))
        channels.extend([mean, sd])
    return np.dstack(channels)[1::3, 1::3]


def observations(images, points, radius):
    return np.stack(
        [
            descriptors(c)
            for im, p in zip(images, points, strict=True)
            for c in crops(im, p, radius)
        ]
    )


@dataclass
class Reconstruction:
    mean: np.ndarray
    transform: np.ndarray
    net: nn.Module

    @classmethod
    def learn(cls, features, seed):
        examples = features[:, DISTANCE < 12].reshape(-1, 27)[::4]
        mean = examples.mean(0)
        values, vectors = np.linalg.eigh(np.cov(examples.T))
        transform = (vectors / np.sqrt(values + 0.1)).astype("f")
        train = torch.from_numpy((examples - mean) @ transform)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(27, 64),
                nn.SiLU(),
                nn.Linear(64, 8),
                nn.Linear(8, 64),
                nn.SiLU(),
                nn.Linear(64, 27),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(1500):
                x = train[torch.randint(len(train), (512,))]
                loss = (net(x + 0.12 * torch.randn_like(x)) - x).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(mean, transform, net.eval())

    @torch.no_grad()
    def maps(self, features):
        x = torch.from_numpy(((features - self.mean) @ self.transform).reshape(-1, 27))
        residual = torch.cat([(self.net(z) - z).square().sum(1) for z in x.split(4096)])
        return {
            key: v.numpy().reshape(features.shape[:3])
            for key, v in (("distance", x.square().sum(1)), ("reconstruct", residual))
        }


def peak(field, radius):
    score = np.where(DISTANCE < radius, cv.blur(field, (5, 5)), -1)
    y, x = np.unravel_index(score.argmax(), score.shape)
    return score[y, x], y, x


def project(field, position, radius, shape, anchor, fraction):
    strength, y, x = anchor
    active = (cv.blur(field, (3, 3)) > strength * fraction) & (DISTANCE < 15)
    if not active[y, x]:
        return np.zeros(shape, bool)
    labels = cv.connectedComponents(active.astype("uint8"))[1]
    scale = radius / 16
    u, v = position[:2] - 15.5 * scale
    transform = np.float32([[scale, 0, u], [0, scale, v]])
    return (
        cv.warpAffine(np.float32(labels == labels[y, x]), transform, shape[::-1]) > 0.5
    )


POLICIES = {
    "distance": ("distance", 10, 0.25),
    "inner": ("reconstruct", 8, 0.25),
    "outer": ("reconstruct", 12, 0.25),
    "wide": ("reconstruct", 10, 0.2),
    "central": ("reconstruct", 10, 0.25),
}


@dataclass
class SurfaceReview:
    model: Crowd
    network: Reconstruction
    floor: float
    limits: dict

    @classmethod
    def fit(cls, model, train, val, seed):
        t, v = [locate(model.detector, ims) for ims in (train, val)]
        net = Reconstruction.learn(observations(train, t, model.radius), seed)
        maps = net.maps(observations(val, v, model.radius))
        limits = {
            name: float(max(peak(f, r)[0] for f in maps[key]))
            for name, (key, r, _) in POLICIES.items()
        }
        return cls(model, net, float(v[:, :-1, 2].min()), limits)

    @classmethod
    def learn(cls, train, val, seed):
        model = Crowd.learn(train, val, seed)
        return None if model is None else cls.fit(model, train, val, seed)

    def options(self, image):
        points = locate(self.model.detector, [image])
        features = observations([image], points, self.model.radius)
        maps = self.network.maps(features)
        out = {}
        for name, (key, r, fraction) in POLICIES.items():
            mask = np.zeros(image.shape[:2], bool)
            for field, p in zip(maps[key], points[0, :-1], strict=True):
                if p[2] < self.floor:
                    continue
                anchor = peak(field, r)
                if anchor[0] > self.limits[name]:
                    mask |= project(
                        field, p, self.model.radius, mask.shape, anchor, fraction
                    )
            if mask.any():
                out[name] = mask
        return out

    def refine(self, image, prior):
        return prior if prior.any() else self.options(image).get("central", prior)


def confidence_gap(scores, spare):
    """Standardize the separation of the weakest retained and strongest spare peaks."""
    return float((scores.min() - spare) / max(float(scores.std()), 1e-6))


def choose(models, val):
    margins = {}
    for seed, model in models.items():
        if model is not None:
            scores = locate(model.detector, val)[:, :-1, 2]
            margins[seed] = confidence_gap(scores, model.limit)
    return (max(margins, key=margins.get) if margins else None), margins


def learn_pair(train, val):
    """Select landmarks using healthy data before fitting both reconstruction starts."""
    models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
    best, _ = choose(models, val)
    if best is None:
        return None
    return {str(s): SurfaceReview.fit(models[best], train, val, s) for s in models}
