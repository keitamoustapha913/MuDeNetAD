"""Reconstruct local appearance within each independently discovered material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    blurred = cv.blur(gray, (3, 3))
    gradient = cv.magnitude(
        cv.Sobel(blurred, cv.CV_32F, 1, 0), cv.Sobel(blurred, cv.CV_32F, 0, 1)
    )
    fields = np.dstack([image.astype("f"), gradient, abs(gray - blurred)])
    return np.dstack([cv.blur(fields, (n, n))[2::4, 2::4] for n in (9, 17, 33)])


def interiors(parts, shape):
    for mask, _ in parts:
        grid = cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
        region = cv.erode(grid, np.ones((7, 7), "B")) > 0
        if region.any():
            yield region


def fit(samples, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(15, 32),
            nn.SiLU(),
            nn.Linear(32, 6),
            nn.SiLU(),
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 15),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        x = torch.from_numpy(samples)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (512,))]
            loss = (net(batch + 0.1 * torch.randn_like(batch)) - batch).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def errors(net, values):
    return np.concatenate(
        [
            ((net(batch) - batch).square().mean(-1)).sqrt().numpy()
            for batch in torch.from_numpy(values).split(16384)
        ]
    )


def field(region, row):
    result = np.zeros(region.shape, "f")
    result[region] = row
    return cv.blur(result, (7, 7))


def outline(response, region, limit):
    peak = response.max()
    if peak <= limit:
        return None
    cut = (peak + np.median(response[region])) / 2
    if cut >= peak:
        return None
    _, labels = cv.connectedComponents((response > cut).astype("B"))
    return labels == labels.ravel()[response.argmax()]


@dataclass
class MaterialReconstruction:
    region: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, parts, train, validation, seed):
        if not len(train) or not len(validation):
            return []
        shape = describe(train[0]).shape[:2]
        models = []
        for region in interiors(parts, shape):
            data = np.stack(
                [
                    describe(im)[region]
                    for images in (train, validation)
                    for im in images
                ]
            )
            samples = data[: len(train)].reshape(-1, 15)
            center = samples.mean(0)
            scale = samples.std(0).clip(0.01)
            normalized = ((data - center) / scale).reshape(-1, 15)
            net = fit(normalized[: len(samples)], seed)
            rows = errors(net, normalized).reshape(data.shape[:2])
            limit = max(float(field(region, row).max()) for row in rows)
            models.append(cls(region, center, scale, net, limit))
        return models

    @staticmethod
    def predict(models, image, prior):
        if not models or prior.any():
            return prior
        features = describe(image)
        result = np.zeros_like(prior)
        for model in models:
            x = (features[model.region] - model.center) / model.scale
            response = field(model.region, errors(model.net, x))
            mask = outline(response, model.region, model.limit)
            if mask is not None:
                result |= (
                    cv.resize(
                        mask.astype("B"),
                        prior.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
        return result
