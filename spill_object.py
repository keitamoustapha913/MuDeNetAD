"""Segment an object from a partial color intrusion using simulated overlays."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.overhang import Overhang, field
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.site_interior import centers

SIDE = 80


def window(image, x, y, side):
    return cv.getRectSubPix(image, (side, side), (float(x), float(y)))


def features(image, hint):
    x = image.astype("f")
    return np.dstack(
        ((x - 128) / 80, (x - cv.blur(x, (7, 7))) / 35, hint.astype("f"))
    ).transpose(2, 0, 1)


def examples(train, parts, r, seed, count=1400, *, wide=False):
    rng = np.random.default_rng(seed)
    images = []
    masks = []
    yy, xx = np.mgrid[:SIDE, :SIDE].astype("f") - (SIDE - 1) / 2
    span = 6 if wide else 5
    for _ in range(count):
        owner, x, y = parts[rng.integers(len(parts))]
        other = (owner + rng.integers(1, len(train))) % len(train)
        base = window(
            train[other],
            x + rng.uniform(-2, 2) * r,
            y + rng.uniform(-2, 2) * r,
            span * r,
        )
        base = cv.resize(base, (SIDE, SIDE), interpolation=cv.INTER_AREA)
        source = window(train[owner], x, y, 2 * r).astype("f")
        source = source * rng.uniform(0.65, 1.25) + rng.normal(0, 20, 3)
        angle = rng.uniform(-np.pi, np.pi)
        a, b = np.cos(angle), np.sin(angle)
        size = rng.uniform(0.55, 2.0 if wide else 1.65) * SIDE / span
        ratio = rng.uniform(0.8, 1.25)
        u = (xx * a - yy * b) / (size * ratio)
        v = (yy * a + xx * b) * ratio / size
        noise = cv.resize(
            rng.standard_normal((7, 7)).astype("f"),
            (SIDE, SIDE),
            interpolation=cv.INTER_CUBIC,
        )
        alpha = np.clip((1 - np.hypot(u, v)) * size + 0.5 + noise * 0.6, 0, 1)
        donor = cv.remap(
            source.astype("f"),
            ((u + 1) * r).astype("f"),
            ((v + 1) * r).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        im = np.clip(base + (donor - base) * alpha[..., None], 0, 255).astype("B")
        # An unknown fraction of the overlay crosses a previously stable area.
        hint = (alpha > 0.5) & (u > rng.uniform(-0.6, 0.8))
        if wide and rng.random() < 0.65:
            hint = (alpha > 0.5) & (
                np.abs(u - rng.uniform(-0.75, 0.75)) < rng.uniform(0.09, 0.35)
            )
            if not hint.any():
                hint = alpha > 0.5
        y0, x0 = np.argwhere(hint).mean(0)
        shift = np.float32([[1, 0, (SIDE - 1) / 2 - x0], [0, 1, (SIDE - 1) / 2 - y0]])

        def move(t, matrix=shift):
            return cv.warpAffine(
                t, matrix, (SIDE, SIDE), borderMode=cv.BORDER_REPLICATE
            )

        images.append(features(move(im), move(hint.astype("f"))))
        masks.append(move(alpha))
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(masks))[
        :, None
    ]


@torch.random.fork_rng(devices=[])
def learn(data, seed, steps=550):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(7, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(32, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 16, 1),
        nn.PixelShuffle(4),
    ).to(memory_format=torch.channels_last)
    x, y = data
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (16,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class SpillObject:
    @classmethod
    def fit(cls, train, valid, seed, *, wide=False):
        support = discover(fit(downsample(train), seed), train)
        if support is None:
            return None
        self = cls()
        self.r = support.scale
        self.span = 6 if wide else 5
        ceiling = field(train[0])
        for im in train[1:]:
            np.maximum(ceiling, field(im), out=ceiling)
        self.detector = Overhang(ceiling, None, {})
        self.limit = max(self.detector.spill(im)[0] for im in valid)
        parts = [
            (i, x, y) for i, im in enumerate(train) for x, y in centers(im, support)
        ]
        self.net = learn(examples(train, parts, self.r, seed, wide=wide), seed)
        radii = []
        for im in valid:
            low = im.min(2)
            signal = cv.medianBlur((low < support.cut).astype("B"), 7)
            contours = cv.findContours(
                signal, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )[0]
            cv.drawContours(signal, contours, -1, 1, -1)
            dist = cv.distanceTransform(signal, cv.DIST_L2, 5)
            radii.extend(dist[y, x] for x, y in centers(im, support))
        self.areas = np.pi * np.quantile(radii, [0.025, 0.975]) ** 2
        return self

    @torch.no_grad()
    def propose(self, image):
        area, hint, _ = self.detector.spill(image)
        if area <= self.limit:
            return None
        y, x = np.rint(np.argwhere(hint).mean(0)).astype(int)
        side = self.span * self.r

        def small(im):
            return cv.resize(
                window(im, x, y, side), (SIDE, SIDE), interpolation=cv.INTER_AREA
            )

        view = features(small(image), small(hint.astype("f")))
        field = self.net(torch.from_numpy(view[None])).sigmoid()[0, 0].numpy()
        mask = cv.resize(field, (side, side)) > 0.5
        h, w = hint.shape
        out = np.zeros_like(hint)
        l, t = x - side // 2, y - side // 2
        u, v = max(0, l), max(0, t)
        right, bottom = min(w, l + side), min(h, t + side)
        out[v:bottom, u:right] = mask[v - t : bottom - t, u - l : right - l]
        if (out & hint).sum() * 2 < area:
            return None
        return out

    def predict(self, image, prior, mode="large"):
        if not prior.any():
            return prior
        mask = self.propose(image)
        if mask is not None and replace(
            self.areas, int(prior.sum()), int(mask.sum()), mode
        ):
            return mask
        return prior


def replace(areas, original, proposed, mode):
    low, high = areas
    if mode == "all":
        return bool(original and proposed)
    if mode == "outside":
        return bool(original and proposed and not low <= proposed <= high)
    if mode == "large":
        return bool(high < proposed < original)
    if mode == "cross":
        return bool(
            (original > high and proposed > high and proposed < original)
            or (0 < original < low and original < proposed < low)
        )
    raise ValueError("Unknown rule")
