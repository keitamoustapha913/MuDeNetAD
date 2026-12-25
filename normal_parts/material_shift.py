"""Learn local appearance changes by altering material in normal crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_wave import train


def channels(image):
    b, g, r = cv.split(image.astype("f"))
    return np.uint8(cv.merge((g, 128 + (b - g) * 5, 128 + (r - g) * 5)).clip(0, 255))


def grayscale(image):
    return cv.cvtColor(cv.cvtColor(image, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)


def alter(source, dest, rng):
    gray = cv.cvtColor(source, cv.COLOR_BGR2GRAY)
    _, mask = cv.threshold(gray, 0, 1, cv.THRESH_OTSU)
    if not mask.any():
        return dest, mask.astype("f")
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    y, x = np.nonzero(mask)
    i = rng.integers(len(y))
    crop = np.zeros_like(mask)
    cv.ellipse(
        crop,
        (int(x[i]), int(y[i])),
        tuple(map(int, rng.integers(10, 48, 2))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    target = (mask * crop).astype("f")
    alpha = cv.GaussianBlur(target, (7, 7), rng.uniform(0.5, 1.8))[..., None]
    tint = rng.normal(0, rng.uniform(3, 26), 3)
    shifted = (source * rng.uniform(0.12, 1.16) + tint).clip(0, 255)
    return np.uint8(dest * (1 - alpha) + shifted * alpha), target


@dataclass
class MaterialShift:
    net: torch.nn.Module
    limit: float
    color: bool = True

    @classmethod
    def learn(cls, images, val, seed, *, color=True):
        with torch.random.fork_rng(devices=[]):
            net = train(
                images,
                (0, 0, *images.shape[1:3][::-1]),
                seed,
                generate=alter,
                transform=channels if color else grayscale,
            )
        model = cls(net, 0.0, color)
        model.limit = max(
            model.response(image)[0].max().item()
            for split in (images, val)
            for image in split
        )
        return model

    @torch.no_grad()
    def response(self, image):
        data = channels(image) if self.color else grayscale(image)
        field = self.net(torch.from_numpy(data[None]))[0].numpy()
        return cv.blur(np.maximum(field, 0), (9, 9)), field

    def predict(self, image):
        score, field = self.response(image)
        _, labels = cv.connectedComponents(np.uint8(field > 0))
        keep = np.unique(labels[score > self.limit])
        region = np.isin(labels, keep[keep > 0])
        return cv.resize(region.astype("f"), image.shape[1::-1]) > 0.5
