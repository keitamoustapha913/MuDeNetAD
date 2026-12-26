"""Learn a distribution of local color given the surrounding light and texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(image):
    x = image.astype("f")
    light = x.mean(2)
    features = [light]
    for width in (5, 17):
        avg = cv.blur(light, (width, width))
        spread = np.sqrt(np.maximum(cv.blur(light * light, (width, width)) - avg**2, 0))
        features.extend((avg, light - avg, spread))
    return np.dstack(features), np.dstack(
        (x[:, :, 0] - x[:, :, 1], x[:, :, 2] - x[:, :, 1])
    )


def residual(pred, target):
    # Triangular factor of the covariance predicted for each pixel.
    scale = nn.functional.softplus(pred[..., 2:4]) + 0.5
    a = (target[..., 0] - pred[..., 0]) / scale[..., 0]
    b = (target[..., 1] - pred[..., 1] - pred[..., 4] * a) / scale[..., 1]
    return torch.stack([a, b], -1), scale


@dataclass
class ChromaContext:
    net: object
    mean: np.ndarray
    scale: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        rng = np.random.default_rng(seed)
        samples = []
        for image in train:
            x, y = describe(image)
            data = np.dstack((x, y)).reshape(-1, 9)
            samples.append(data[rng.integers(len(data), size=2048)])
        data = np.concatenate(samples)
        mean = data[:, :7].mean(0, dtype=np.float64).astype("f")
        scale = data[:, :7].std(0, dtype=np.float64).astype("f").clip(1)
        x = torch.from_numpy((data[:, :7] - mean) / scale)
        y = torch.from_numpy(data[:, 7:])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(7, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 5),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for _ in range(1600):
                idx = torch.randint(len(x), (1024,))
                z, std = residual(net(x[idx]), y[idx])
                loss = (0.5 * z.square() + std.log()).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), mean, scale, {})
        peaks = [model.fields(im)[1].max((0, 1)) for im in val]
        model.limits = {"max": np.max(peaks, 0).tolist()}
        return model

    @torch.no_grad()
    def fields(self, image):
        x, y = describe(image)
        z, _ = residual(
            self.net(torch.from_numpy((x - self.mean) / self.scale)),
            torch.from_numpy(y),
        )
        z = z.numpy()

        def norm(v):
            return cv.magnitude(*cv.split(v))

        return norm(z), np.dstack([norm(cv.blur(z, (w, w))) for w in (3, 7, 15)])

    def masks(self, image):
        raw, fields = self.fields(image)
        strength = (fields / np.maximum(np.float32(self.limits["max"]), 1e-6)).max(2)
        out = {}
        for factor in (1.0, 1.25, 1.5, 2.0):
            support = strength > factor
            if not support.any():
                continue
            for grow in (0.4, 0.6):
                _, labels = cv.connectedComponents(np.uint8(strength > grow))
                region = np.isin(labels, np.unique(labels[support]))
                for cutoff in (2, 3, 4):
                    out[f"{factor}_{grow}_{cutoff}"] = region & (raw > cutoff)
        return out
