"""Learn to outline curved surface damage using altered healthy component crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_interior import crops
from .site_scar import channels


def simulate(c, rng):
    h, w = c.shape[:2]
    yy, xx = np.mgrid[:h, :w] - h / 2
    theta = rng.uniform(0, np.pi)
    u = xx * np.cos(theta) + yy * np.sin(theta) - rng.uniform(-5, 5)
    v = yy * np.cos(theta) - xx * np.sin(theta) - rng.uniform(-9, 9)
    length = rng.uniform(6, 23)
    width = rng.uniform(1, 4)
    curve = rng.uniform(-6, 6) * (u / length) ** 2
    noise = cv.resize(
        rng.standard_normal((6, 6)).astype("f"), (w, h), interpolation=cv.INTER_CUBIC
    )
    v += curve + noise * rng.uniform(0, 1.3)
    d = (1 - np.hypot(u / length, v / width)) * width
    alpha = np.clip(d + 0.7, 0, 1)
    if rng.random() < 0.30:
        alpha *= 0
    dark = c * rng.uniform(0.12, 0.85) + rng.uniform(-10, 10, 3)
    out = c + (dark - c) * alpha[..., None]
    return out.clip(0, 255).astype("uint8"), alpha.astype("f")


def reduce_crop(c):
    return cv.resize(c, (48, 48), interpolation=cv.INTER_AREA)


@torch.random.fork_rng(devices=[])
def fit(train, seed, steps=400, edit=simulate):
    rng = np.random.default_rng(seed)
    data = []
    for c in train:
        im, y = edit(reduce_crop(c), rng)
        data.append(np.vstack([channels(im), y[None]]))
    data = torch.from_numpy(np.stack(data))
    nn = torch.nn
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(7, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1, stride=2),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 4, 1),
        nn.PixelShuffle(2),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        b = data[torch.randint(len(data), (16,))]
        loss = nn.functional.binary_cross_entropy_with_logits(net(b[:, :7]), b[:, 7:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, images):
    for i in range(0, len(images), 32):
        small = [reduce_crop(c) for c in images[i : i + 32]]
        x = torch.from_numpy(np.stack([channels(c) for c in small]))
        prob = net(x)[:, 0].sigmoid().numpy()
        for crop, m in zip(small, prob, strict=True):
            gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
            drop = np.maximum(0, cv.blur(gray, (13, 13)) - gray)
            yield cv.blur(drop, (13, 13)), cv.blur(m, (13, 13)), m


def peak(field):
    return field[6:-6, 6:-6].max()


def outline(field):
    """Trace the connected response at the strongest interior point."""
    y, x = np.unravel_index(field[6:-6, 6:-6].argmax(), field[6:-6, 6:-6].shape)
    _, labels = cv.connectedComponents((field > peak(field) * 0.5).astype("uint8"))
    return labels == labels[y + 6, x + 6]


@dataclass
class Curved:
    support: object
    net: torch.nn.Module
    limits: np.ndarray
    names = ("curved_contrast", "curved_raw", "curved_neural")

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None:
            return None
        a = [crop for im in train for _, crop in crops(im, support)]
        b = [crop for im in val for _, crop in crops(im, support)]
        if not a or not b:
            return None
        net = fit(a, seed)
        limits = np.max(
            [[peak(m) for m in pair[:2]] for pair in fields(net, a + b)], axis=0
        )
        return cls(support, net, limits)

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        result = [np.zeros_like(prior) for _ in self.names]
        parts = list(crops(image, self.support))
        predictions = fields(self.net, [c for _, c in parts])
        r = self.support.scale
        for ((x, y), _), maps in zip(parts, predictions, strict=True):
            control, smooth, raw = maps
            # Hold the alarm fixed while comparing raw and smoothed outlines.
            learned = peak(smooth) > self.limits[1]
            votes = (peak(control) > self.limits[0], learned, learned)
            for out, field, accepted in zip(
                result, (control, raw, smooth), votes, strict=True
            ):
                if accepted:
                    mask = cv.resize(outline(field).astype("f"), (2 * r, 2 * r))
                    out[y - r : y + r, x - r : x + r] |= mask > 0.5
        return result
