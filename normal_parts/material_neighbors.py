"""Predict local appearance from surrounding normal material and spatial statistics."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(image):
    color = cv.cvtColor(image, cv.COLOR_BGR2YCrCb).astype("f")
    gray = color[:, :, 0]
    detail = np.dstack([abs(gray - cv.blur(gray, (n, n))) for n in (3, 7, 17)])

    def pool(x):
        return cv.resize(x, None, fx=0.125, fy=0.125, interpolation=cv.INTER_AREA)

    mean = pool(color)
    deviation = np.sqrt((pool(color**2) - mean**2).clip(0))
    return np.dstack((mean, np.log1p(deviation), np.log1p(pool(detail))))


def context(x):
    # Both rings omit the target cell and its eight immediate neighbors.
    def total(values, width):
        return cv.boxFilter(
            values, -1, (width, width), normalize=False, borderType=cv.BORDER_CONSTANT
        )

    valid = np.ones(x.shape[:2], "f")
    inner = total(x, 3)
    count = total(valid, 3)
    return np.dstack(
        [
            (total(x, n) - inner) / (total(valid, n) - count).clip(1)[..., None]
            for n in (7, 15)
        ]
    )


def fit(x, mean, scale, seed):
    h, w, d = mean.shape
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4 * d, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, d),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        static = torch.from_numpy(np.dstack((mean, scale)).reshape(-1, 2 * d))
        inputs = torch.from_numpy(
            np.stack([context(im) for im in x]).reshape(-1, 2 * d)
        )
        targets = torch.from_numpy(x.reshape(-1, d))
        for _ in range(900):
            idx = torch.randint(len(inputs), (768,))
            pred = net(torch.cat([inputs[idx], static[idx % (h * w)]], 1))
            loss = nn.functional.smooth_l1_loss(pred, targets[idx], beta=0.25)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def select(field, limit, shape, fraction):
    value = cv.resize(field, shape[::-1])
    strong = value > limit
    if not strong.any():
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents(np.uint8(value > fraction * limit))
    return np.isin(labels, np.unique(labels[strong]))


class ThresholdMasks:
    def masks(self, image):
        return {
            f"{name}_{fraction}": select(
                field, self.limits[name], image.shape[:2], fraction
            )
            for name, field in self.fields(image).items()
            for fraction in (0.25, 0.5)
        }


@dataclass
class MaterialNeighbors(ThresholdMasks):
    network: nn.Module
    offset: np.ndarray
    divisor: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    spread: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        data = np.stack([describe(im) for im in train])
        offset = data.mean((0, 1, 2))
        divisor = data.std((0, 1, 2)).clip(0.01)
        x = (data - offset) / divisor
        mean = x.mean(0)
        scale = x.std(0)
        net = fit(x, mean, scale, seed)
        model = cls(net, offset, divisor, mean, scale, None, {})
        model.spread = np.sqrt(
            np.mean([(im - model.predict_features(im)) ** 2 for im in x], axis=0)
        )
        for im in val:
            for k, v in model.fields(im).items():
                model.limits[k] = max(model.limits.get(k, 0.0), float(v.max()))
        return model

    @torch.no_grad()
    def predict_features(self, x):
        return self.network(
            torch.from_numpy(np.dstack((context(x), self.mean, self.scale)))
        ).numpy()

    def fields(self, image):
        x = (describe(image) - self.offset) / self.divisor
        fields = {}
        for name, center, spread in (
            ("normal", self.mean, self.scale),
            ("predicted", self.predict_features(x), self.spread),
        ):
            z = (x - center) / (spread + 0.15)
            energy = (z * z).mean(2)
            for width in (3, 7):
                fields[f"{name}_{width}"] = cv.blur(energy, (width, width))
        return fields


@dataclass
class LocalCalibration(ThresholdMasks):
    base: MaterialNeighbors
    background: dict
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        base = MaterialNeighbors.learn(train, val, seed)
        samples = {}
        for im in train:
            for name, value in base.fields(im).items():
                samples.setdefault(name, []).append(value)
        background = {
            name: cv.blur(np.quantile(values, 0.99, axis=0).astype("f"), (3, 3))
            for name, values in samples.items()
        }
        model = cls(base, background, {})
        for im in val:
            for name, value in model.fields(im).items():
                model.limits[name] = max(
                    model.limits.get(name, 0.0), float(value.max())
                )
        return model

    def fields(self, image):
        return {
            k: x / (self.background[k] + 0.25)
            for k, x in self.base.fields(image).items()
        }


@dataclass
class JointCalibration(ThresholdMasks):
    """Learn which feature errors normally occur together at each location."""

    base: MaterialNeighbors
    precision: dict
    limits: dict

    def residuals(self, image):
        x = (describe(image) - self.base.offset) / self.base.divisor
        return {
            "normal": x - self.base.mean,
            "predicted": x - self.base.predict_features(x),
        }

    @classmethod
    def learn(cls, train, val, seed):
        base = MaterialNeighbors.learn(train, val, seed)
        model = cls(base, {}, {})
        moments = {}
        for image in train:
            for name, r in model.residuals(image).items():
                covariance = r[..., None] * r[..., None, :]
                if name not in moments:
                    moments[name] = np.zeros_like(covariance)
                moments[name] += covariance
        for name, value in moments.items():
            model.precision[name] = np.linalg.inv(
                value / len(train) + 0.02 * np.eye(value.shape[-1], dtype="f")
            )
        for image in val:
            for name, value in model.fields(image).items():
                model.limits[name] = max(
                    model.limits.get(name, 0.0), float(value.max())
                )
        return model

    def fields(self, image):
        fields = {}
        for name, r in self.residuals(image).items():
            score = np.einsum("...i,...ij,...j->...", r, self.precision[name], r)
            for width in (3, 7):
                fields[f"{name}_{width}"] = cv.blur(score, (width, width))
        return fields


@dataclass
class PixelCalibration:
    """Restrict coarse alarms to pixels with unusual color for their position."""

    base: MaterialNeighbors
    center: np.ndarray
    spread: np.ndarray
    threshold: float

    @property
    def limits(self):
        return self.base.limits

    @classmethod
    def learn(cls, train, val, seed):
        base = MaterialNeighbors.learn(train, val, seed)
        center = np.mean(train, axis=0, dtype=np.float32)
        variance = np.zeros_like(center)
        for im in train:
            variance += (im - center) ** 2
        model = cls(base, center, np.sqrt(variance / len(train)) + 5, 0.0)
        model.threshold = float(
            np.quantile(np.stack([model.score(im) for im in val]), 0.999)
        )
        return model

    def score(self, image):
        return np.mean(((image - self.center) / self.spread) ** 2, axis=2)

    def masks(self, image):
        proposals = self.base.masks(image)
        unusual = self.score(image) > self.threshold
        return {key: mask & unusual for key, mask in proposals.items()}


@dataclass
class ObservedRange:
    """Keep local evidence outside normal color ranges, including rare appearances."""

    base: PixelCalibration
    low: np.ndarray
    high: np.ndarray

    @property
    def limits(self):
        return self.base.limits

    @classmethod
    def learn(cls, train, val, seed):
        base = PixelCalibration.learn(train, val, seed)
        low = train[0].copy()
        high = low.copy()
        for split in (train, val):
            for image in split:
                np.minimum(low, image, out=low)
                np.maximum(high, image, out=high)
                if split is train:
                    for name, v in base.base.fields(image).items():
                        base.limits[name] = max(base.limits[name], float(v.max()))
        return cls(base, low, high)

    def masks(self, image):
        outlier = ((image < self.low) | (image > self.high)).any(2)
        return {key: mask & outlier for key, mask in self.base.masks(image).items()}
