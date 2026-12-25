"""Predict edited pixels directly with one fully convolutional model."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .outline_pairs import paste


def channels(image):
    half = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype(
        "f"
    )
    local = cv.GaussianBlur(half, (5, 5), 1)
    return np.concatenate([(half - 128) / 64, (half - local) / 16], 2)


def restore(image, edited, truth):
    """Keep the insertion and its shadow, removing blur outside their support."""
    # The simulated shadow shifts by at most 6 px per axis. Its Gaussian
    # kernel extends 8 more pixels and the final antialias filter adds one.
    local = cv.dilate(np.uint8(truth), np.ones((31, 31), "uint8")).astype(bool)
    result = image.copy()
    result[local] = edited[local]
    return result


def crops(images, seed=23, *, local=False):
    """Sample edited and original views from normal photographs only."""
    generator = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 1)
    views = []
    masks = []
    for im in images:
        pair = paste(im, generator)
        if pair is None:
            continue
        edited, truth = pair
        if local:
            edited = restore(im, edited, truth)
        yy, xx = np.where(truth)
        for view, positive in ((edited, True), (im, False)):
            data = channels(view)
            h, w = data.shape[:2]
            if positive:
                center = np.array([xx.mean(), yy.mean()]) * 0.5 + rng.uniform(
                    -20, 20, 2
                )
            else:
                center = rng.uniform([32, 32], [w - 32, h - 32])
            x, y = np.int32(np.clip(center - 32, 0, [w - 64, h - 64]))
            views.append(data[y : y + 64, x : x + 64])
            if positive:
                small = cv.resize(
                    truth.astype("f"), (w, h), interpolation=cv.INTER_AREA
                )
                masks.append(small[y : y + 64, x : x + 64])
            else:
                masks.append(np.zeros((64, 64), "f"))
    return torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2), torch.from_numpy(
        np.stack(masks)
    )[:, None]


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class DensePaste(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(block(6, 12), block(12, 12))
        self.middle = nn.Sequential(nn.MaxPool2d(2), block(12, 16), block(16, 16))
        self.high = nn.Sequential(
            nn.MaxPool2d(2), block(16, 24), block(24, 24), block(24, 24)
        )
        self.decode = block(40, 16)
        self.head = nn.Sequential(block(28, 12), nn.Conv2d(12, 1, 1))

    def features(self, x):
        a = self.low(x)
        b = self.middle(a)
        c = self.high(b)
        d = self.decode(torch.cat([b, F.interpolate(c, size=b.shape[2:])], 1))
        return self.head[0](torch.cat([a, F.interpolate(d, size=a.shape[2:])], 1))

    def forward(self, x):
        return self.head[1](self.features(x))

    @classmethod
    def fit(cls, sets, seed, steps=1400):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls().to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for i in range(steps):
                x, y = sets[i % len(sets)]
                idx = torch.randint(len(x), (12,))
                batch, target = x[idx], y[idx]
                for axis in (2, 3):
                    if torch.rand(()) < 0.5:
                        batch, target = batch.flip(axis), target.flip(axis)
                logits = net(batch.contiguous(memory_format=torch.channels_last))
                prob = logits.sigmoid()
                dice = (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
                loss = F.binary_cross_entropy_with_logits(logits, target) + 0.3 * (
                    1 - dice
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def field(self, image):
        x = torch.from_numpy(channels(image)).permute(2, 0, 1)[None]
        return self(x)[0, 0].numpy()


def propose(field, shape):
    smooth = cv.GaussianBlur(field, (5, 5), 1)
    peak = smooth.max()
    threshold = min(0.0, float(peak) - 1.0)
    _, labels = cv.connectedComponents(np.uint8(smooth > threshold))
    region = labels == labels.flat[smooth.argmax()]
    mask = (
        cv.resize(region.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST)
        > 0
    )
    return float(peak), mask


class DenseDetector:
    """Calibrate a shared predictor on normal target photographs only."""

    def __init__(self, model, limit):
        self.model = model
        self.limit = limit

    @classmethod
    def calibrate(cls, model, validation):
        return cls(
            model, max(propose(model.field(im), im.shape[:2])[0] for im in validation)
        )

    def predict(self, image, *, positive=False):
        peak, mask = propose(self.model.field(image), image.shape[:2])
        limit = max(0, self.limit) if positive else self.limit
        return mask if peak > limit else np.zeros_like(mask)
