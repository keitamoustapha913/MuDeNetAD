"""Recognize exposed background by learning from stable foreground and exterior."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .outline_completion import border, gray


def describe(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype(
        "f"
    )
    light = small.mean(2)
    features = [small, small[:, :, 0] - light, small[:, :, 2] - light]
    for w in (3, 7):
        mu = cv.blur(light, (w, w))
        features.extend((mu, np.sqrt((cv.blur(light**2, (w, w)) - mu**2).clip(0))))
    return np.dstack(features)


@dataclass
class Intrusion:
    net: object
    mean: np.ndarray
    scale: np.ndarray
    interior: np.ndarray
    limits: dict
    compact: bool = False

    @classmethod
    def learn(cls, train, val, seed, *, compact=False):
        rng = np.random.default_rng(seed)
        threshold = np.quantile(
            np.concatenate([border(gray(im)) for im in train]), 0.997
        )
        stable = np.mean(
            [
                cv.resize(
                    np.float32(gray(im) > threshold),
                    None,
                    fx=0.5,
                    fy=0.5,
                    interpolation=cv.INTER_AREA,
                )
                for im in train
            ],
            0,
        )
        masks = [
            cv.erode(np.uint8(x), np.ones((5, 5), np.uint8)) > 0
            for x in (stable > 0.99, stable < 0.01)
        ]
        if min(m.sum() for m in masks) < 100:
            return None
        samples = []
        for image in train:
            x = describe(image)
            samples.append([x[m][rng.integers(m.sum(), size=512)] for m in masks])
        data = np.asarray(samples, dtype="f")
        mean = data.mean((0, 1, 2), dtype=np.float64).astype("f")
        scale = data.std((0, 1, 2), dtype=np.float64).astype("f").clip(1)
        x = torch.from_numpy((data - mean) / scale).reshape(-1, data.shape[-1])
        y = torch.arange(2).float().repeat_interleave(512).repeat(len(train))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.shape[1], 24),
                nn.SiLU(),
                nn.Linear(24, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.006)
            for _ in range(800):
                ids = torch.randint(len(x), (1024,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[ids]).flatten(), y[ids]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), mean, scale, masks[0], {}, compact)
        for split, images in (("train", train), ("val", val)):
            model.limits[split] = np.max(
                [[area for area, _ in model.components(image)] for image in images], 0
            ).tolist()
        return model

    @torch.no_grad()
    def components(self, image):
        x = describe(image)
        p = (
            self.net(torch.from_numpy((x - self.mean) / self.scale))
            .sigmoid()
            .numpy()[:, :, 0]
        )
        for threshold in (0.5, 0.9, 0.99):
            _, labels, stats, _ = cv.connectedComponentsWithStats(
                np.uint8((p > threshold) & self.interior)
            )
            if len(stats) < 2:
                yield 0, None
                continue
            j = 1 + int(np.argmax(stats[1:, 4]))
            if self.compact:
                _, peak, _, point = cv.minMaxLoc(
                    cv.distanceTransform(np.uint8(labels > 0), cv.DIST_L2, 5)
                )
                j = labels[point[1], point[0]]
                yield float(peak), labels == j
            else:
                yield int(stats[j, 4]), labels == j

    def masks(self, image):
        out = {}
        for i, (area, mask) in enumerate(self.components(image)):
            if area <= max(v[i] for v in self.limits.values()):
                continue
            raw = cv.resize(
                np.uint8(mask), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            for w in (1, 9, 17):
                out[f"{i}_{w}"] = (
                    cv.dilate(raw, cv.getStructuringElement(cv.MORPH_ELLIPSE, (w, w)))
                    > 0
                )
        return out
