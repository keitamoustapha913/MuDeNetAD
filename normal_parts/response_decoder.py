"""Decode normal-relative features into masks of local changes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dense_paste import block
from .spatial_response import NormalResponse, extract


def features(model, image):
    _, hidden, raw = extract(model, image)
    return np.concatenate([raw, hidden], axis=-1)


def relative(profile, x):
    return np.concatenate([x, np.arcsinh((x - profile.mean) / profile.scale)], axis=-1)


def modify(image, rng):
    """Produce local color changes, narrow marks and misplaced normal textures."""
    h, w = image.shape[:2]
    x, y = rng.integers([w, h])
    radius = int(rng.integers(5, 45))
    mask = np.zeros((h, w), "uint8")
    cv.ellipse(
        mask,
        (int(x), int(y)),
        (radius, int(rng.integers(1, radius + 1))),
        float(rng.uniform(0, 180)),
        0,
        360,
        1,
        -1,
    )
    alpha = cv.GaussianBlur(mask.astype("f"), (9, 9), float(rng.uniform(0.5, 2.5)))[
        ..., None
    ]
    if rng.random() < 0.5:
        donor = np.roll(image, rng.integers([h, w]), axis=(0, 1))
    else:
        donor = np.clip(image.astype("f") + rng.normal(0, 55, 3), 0, 255)
    return np.uint8(image * (1 - alpha) + alpha * donor), mask.astype(bool)


def samples(model, train):
    it = iter(train)
    profile = NormalResponse.fit(
        np.stack([features(model, next(it)) for _ in range(64)])
    )
    rng = np.random.default_rng(247)
    xs, ys = [], []
    for _ in range(128):
        image = next(it)
        edited, truth = modify(image, rng)
        y, x = np.where(truth)
        for im, changed in ((edited, True), (image, False)):
            data = relative(profile, features(model, im))
            h, w = data.shape[:2]
            center = (
                np.array([x.mean(), y.mean()]) / 4 + rng.uniform(-7, 7, 2)
                if changed
                else rng.uniform([0, 0], [w, h])
            )
            left, top = np.int32(np.clip(center - 16, 0, [w - 32, h - 32]))
            target = (
                cv.resize(truth.astype("f"), (w, h), interpolation=cv.INTER_AREA)
                if changed
                else np.zeros((h, w), "f")
            )
            xs.append(data[top : top + 32, left : left + 32].copy())
            ys.append(target[top : top + 32, left : left + 32].copy())
    return profile, (
        torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2),
        torch.from_numpy(np.stack(ys))[:, None],
    )


class Decoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            block(36, 16), block(16, 16), block(16, 12), nn.Conv2d(12, 1, 1)
        )

    @classmethod
    def fit(cls, sets, seed, *, spatial, steps=900):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls().to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for i in range(steps):
                x, y = sets[i % len(sets)]
                idx = torch.randint(len(x), (16,))
                data, target = x[idx], y[idx]
                if not spatial:
                    data[:, 18:] = 0
                logits = net(data.contiguous(memory_format=torch.channels_last))
                prob = logits.sigmoid()
                dice = (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
                loss = F.binary_cross_entropy_with_logits(logits, target) + 0.3 * (
                    1 - dice
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.spatial = spatial
        return net.eval()

    @torch.no_grad()
    def field(self, data):
        x = torch.from_numpy(data).permute(2, 0, 1)[None]
        if not self.spatial:
            x = x.clone()
            x[:, 18:] = 0
        return self(x)[0, 0].numpy()


def decode(field, shape):
    smooth = cv.GaussianBlur(field, (3, 3), 0.75)
    peak = float(smooth.max())
    active = smooth > min(0.0, peak - 1.0)
    _, labels = cv.connectedComponents(active.astype("uint8"))
    mask = labels == labels.flat[smooth.argmax()]

    def resize(m):
        return (
            cv.resize(m.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )

    return peak, resize(mask), resize(active)


def predict(model, profile, head, image, limit, *, union=False):
    data = relative(profile, features(model, image))
    peak, single, multiple = decode(head.field(data), image.shape[:2])
    if peak <= limit:
        return np.zeros_like(single)
    return multiple if union else single
