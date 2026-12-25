"""Model fine surface texture by predicting a pixel from its surroundings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

WIDTH = 9


def gray(images):
    return np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images])


def fit(data, seed, steps=500):
    """Fit on random normal patches, then fold local centering into the weights."""
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Conv2d(1, 12, 5), nn.SiLU(), nn.Conv2d(12, 1, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    j, l = np.indices((5, 5))
    for _ in range(steps):
        k, y, x = rng.integers(np.array(data.shape) - [0, 4, 4], size=(2048, 3)).T
        t = torch.from_numpy(
            data[k[:, None, None], y[:, None, None] + j, x[:, None, None] + l]
        ).float()
        t = (t - t[:, [1, 2, 2, 3], [2, 1, 3, 2]].mean(1)[:, None, None]) / 16
        target = t[:, 2, 2].clone()
        t[:, 2, 2] = 0
        z = model(t[:, None]).flatten()
        loss = (z - target).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = model[0].weight
        w[:, :, 2, 2] = 0
        share = w.sum((2, 3)) / 4
        for y, x in [(1, 2), (2, 1), (2, 3), (3, 2)]:
            w[:, :, y, x] -= share
    return model.eval()


def predict_center(model, v):
    mean = (
        v[:, :, 1:-3, 2:-2]
        + v[:, :, 3:-1, 2:-2]
        + v[:, :, 2:-2, 1:-3]
        + v[:, :, 2:-2, 3:-1]
    ) / 4
    return mean + 16 * model(v / 16)


@torch.no_grad()
def responses(model, images):
    for x in torch.from_numpy(images).split(4):
        v = x.float()[:, None]
        errors = (v[:, :, 2:-2, 2:-2] - predict_center(model, v)).abs()[:, 0].numpy()
        for im, q in zip(x.numpy(), errors, strict=True):
            u = im.astype("f")
            g = abs(u - cv.GaussianBlur(u, (7, 7), 1.2))[2:-2, 2:-2]
            yield np.stack([cv.blur(arr, (WIDTH, WIDTH)) for arr in (q, g)])


def envelope(fields):
    result = next(fields).copy()
    for field in fields:
        np.maximum(result, field, out=result)
    return result


def support(field, cutoff):
    """Follow a peak through contiguous responses beyond normal training variation."""
    y, x = np.unravel_index(field.argmax(), field.shape)
    if field[y, x] <= cutoff:
        return np.zeros(field.shape, bool)
    _, labels = cv.connectedComponents(np.uint8(field > 1))
    if labels[y, x] == 0:
        return np.zeros(field.shape, bool)
    dy, dx = np.ogrid[: len(field), : field.shape[1]]
    return (labels == labels[y, x]) & (
        (dy - y) ** 2 + (dx - x) ** 2 <= (2 * WIDTH) ** 2
    )


@dataclass
class PixelContext:
    net: nn.Module
    scale: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, train, val, seed=42):
        data = gray(train)
        model = fit(data, seed)
        scale = envelope(responses(model, data)) + 0.5
        limits = np.maximum(
            1,
            np.max(
                [(r / scale).max((1, 2)) for r in responses(model, gray(val))], axis=0
            ),
        )
        return cls(model, scale, limits)

    def proposals(self, image):
        fields = next(responses(self.net, gray([image]))) / self.scale
        neural, blur = [support(f, c) for f, c in zip(fields, self.limits, strict=True)]
        joint = np.zeros_like(neural)
        if (neural & blur).any():
            joint = neural | blur
        return {
            name: np.pad(m, 2)
            for name, m in (("neural", neural), ("blur", blur), ("joint", joint))
            if m.any()
        }


@dataclass
class PixelDetector:
    prior: object
    model: PixelContext

    @classmethod
    def learn(cls, train, val, seed=42):
        from .fragment_extent import FragmentContext

        return cls(
            FragmentContext.learn(train, val, seed),
            PixelContext.learn(train, val, seed),
        )

    def predict(self, image):
        before = self.prior.predict(image)
        if before.any():
            return before
        return self.model.proposals(image).get("joint", before)
