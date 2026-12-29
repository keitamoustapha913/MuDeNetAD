"""Learn to segment thin foreign material in automatically discovered regions."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn


def inputs(im):
    return cv.cvtColor(
        cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA),
        cv.COLOR_BGR2YCrCb,
    )


def synth(images, parts, seed, n=2400):
    """Insert randomly shaded, antialiased strokes into healthy crops."""
    rng = np.random.default_rng(seed)
    h, w = images[0].shape[:2]
    region = cv.resize(
        np.max([a for a, _ in parts], 0).astype("B"),
        (w, h),
        interpolation=cv.INTER_NEAREST,
    )
    coords = np.argwhere(region)
    data = []
    for i in range(n):
        y, x = np.clip(coords[rng.integers(len(coords))] - 32, 0, [h - 64, w - 64])
        patch = images[rng.integers(len(images))][y : y + 64, x : x + 64].copy()
        mask = np.zeros((64, 64), "B")
        start = rng.integers(6, 58, 2)
        angle = rng.uniform(0, 2 * np.pi)
        end = start + np.rint(
            rng.uniform(14, 65) * np.array([np.sin(angle), np.cos(angle)])
        ).astype(int)
        width = int(rng.integers(1, 9))
        cv.line(mask, start, end, 255, width, cv.LINE_AA)
        a = cv.GaussianBlur(mask, (3, 3), 0.65)[:, :, None] / 255 * rng.uniform(0.65, 1)
        color = np.array(
            [rng.uniform(20, 230), rng.uniform(115, 155), rng.uniform(85, 139)]
        )
        obj = color + rng.normal(0, 5, (64, 64, 1))
        obj[:, :, 0] += cv.distanceTransform(
            (mask > 127).astype("B"), cv.DIST_L2, 3
        ) * rng.uniform(-20, 20)
        patch[:] = np.clip((1 - a) * patch + a * obj, 0, 255)
        data.append(np.dstack((patch, mask)))
    return torch.from_numpy(np.stack(data)).permute(0, 3, 1, 2).float()


def norm(z):
    return (z - z.new_tensor([120, 145, 105])[None, :, None, None]) / z.new_tensor(
        [55, 20, 20]
    )[None, :, None, None]


def fit(data, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        c = 3
        for d in (1, 1, 2, 4, 1):
            layers.extend((nn.Conv2d(c, 12, 3, padding=d, dilation=d), nn.SiLU()))
            c = 12
        net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(steps):
            batch = data[torch.randint(len(data), (12,))]
            pred = net(norm(batch[:, :3]))
            target = batch[:, 3:] / 255
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, target, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def fields(net, ims):
    return np.stack(
        [
            net(norm(torch.from_numpy(inputs(im)).permute(2, 0, 1)[None].float()))[
                0, 0
            ].numpy()
            for im in ims
        ]
    )


def cores(parts, shape):
    for mask, _ in parts:
        region = cv.resize(
            mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
        )
        core = cv.erode(region, np.ones((13, 13), "B")) > 0
        if core.any():
            yield core


def peaks(z, regions):
    field = cv.blur(z, (3, 3))
    return np.array([field[region].max() for region in regions])


@dataclass
class Stroke:
    net: nn.Module
    regions: list[np.ndarray]
    limits: np.ndarray

    @classmethod
    def learn(cls, parts, train, validation, seed):
        small = [inputs(im) for im in train]
        shape = small[0].shape[:2]
        regions = list(cores(parts, shape))
        if not regions or min(shape) < 64:
            return None
        net = fit(synth(small, parts, seed), seed)
        limits = np.maximum.reduce(
            [peaks(fields(net, [im])[0], regions) for im in chain(train, validation)]
        )
        return cls(net, regions, limits)

    def segment(self, z, shape):
        smooth = cv.blur(z, (3, 3))
        result = np.zeros_like(z, bool)
        for core, limit in zip(self.regions, self.limits, strict=True):
            if smooth[core].max() <= limit:
                continue
            _, labels = cv.connectedComponents(((z > 0) & core).astype("B"))
            ids = np.unique(labels[core & (smooth > limit)])
            result |= np.isin(labels, ids[ids > 0])
        return (
            cv.resize(result.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )

    def predict(self, image, prior):
        if prior.any():
            return prior
        return self.segment(fields(self.net, [image])[0], prior.shape)
