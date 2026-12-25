"""Learn to locate missing, displaced or added material using an entire normal zone."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .zone_surface import ZoneSurface, components, windows


class ShapeNet(nn.Module):
    """Combine fine edges with context from the full region via dilated convolutions."""

    def __init__(self):
        super().__init__()

        def layer(i, o, s=1, d=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride=s, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(o),
                nn.SiLU(),
            )

        self.stem = nn.Sequential(layer(3, 16, 2), layer(16, 16))
        self.mid = nn.Sequential(layer(16, 24, 2), layer(24, 24))
        self.deep = nn.Sequential(
            layer(24, 32, 2),
            layer(32, 32),
            layer(32, 32, 1, 2),
            layer(32, 32, 1, 3),
            layer(32, 32),
        )
        self.up = nn.Sequential(layer(56, 24), layer(24, 24))
        self.last = nn.Sequential(layer(40, 16), layer(16, 16), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        a = self.stem(x.permute(0, 3, 1, 2).float() / 128 - 1)
        b = self.mid(a)
        c = self.deep(b)

        def merge(x, y):
            return torch.cat(
                [
                    x,
                    F.interpolate(
                        y, size=x.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )

        return self.last(merge(a, self.up(merge(b, c))))[:, 0]


def augment(row, mode, rng):
    """Use the longer tail of the principal axis to sample cuts and bends.

    The bend target covers both the old and new locations of the displaced material.
    """
    im, bg, m, center = row
    out = im.copy()
    target = np.zeros(m.shape, "f")
    if mode == 0:
        return out, target
    y, x = np.nonzero(m)
    xy = np.column_stack([x, y]) - center
    axis = np.linalg.eigh(xy.T @ xy)[1][:, -1]
    z = xy @ axis
    if (z**3).mean() < 0:
        axis = -axis
        z = -z
    if mode in [1, 2, 3, 4, 5, 6, 7]:
        side = 1 if mode in [1, 2, 3, 6, 7] else -1
        t = rng.uniform(-0.45, 0.82) * max(z * side)
        if mode in [2, 3, 6, 7]:
            t = rng.uniform(0.29, 0.83) * max(z)
        cut = z * side > t
        target[y[cut], x[cut]] = 1
        erase = cv.dilate(target, np.ones((3, 3), "uint8")) > 0
        out[erase] = bg[erase]
        if mode in [6, 7]:
            pivot = tuple(center + axis * t)
            mat = cv.getRotationMatrix2D(
                pivot, rng.choice([-1, 1]) * rng.uniform(18, 107), 1
            )
            shifted = cv.warpAffine(im, mat, (112, 112))
            a = cv.warpAffine(target, mat, (112, 112))
            out = np.uint8(out * (1 - a[..., None]) + shifted * a[..., None])
            target = np.maximum(target, a)
    elif mode in [8, 9]:
        cut = np.linalg.norm(xy - xy[rng.integers(len(xy))], axis=1) < rng.uniform(
            2, 15
        )
        target[y[cut], x[cut]] = 1
        a = cv.GaussianBlur(target, (3, 3), 0.65)[..., None] * rng.uniform(0.5, 1)
        out = np.uint8(im * (1 - a) + rng.uniform(0, 255, 3) * a)
    else:
        angle = rng.uniform(0, 180)
        size = tuple(rng.uniform([14, 7], [56, 25]))
        for _ in range(10):
            target.fill(0)
            p = tuple(map(int, rng.integers(16, 96, 2)))
            cv.fillConvexPoly(target, np.int32(cv.boxPoints((p, size, angle))), 1)
            if target[m].sum() < 8:
                break
        source = np.median(im[m], axis=0) + rng.normal(0, 12, 3)
        a = cv.GaussianBlur(target, (7, 7), rng.uniform(0.6, 1.4))[..., None]
        out = np.uint8(im * (1 - a) + source.clip(0, 255) * a)
    return out, target


def fit(body, tiles, seed, steps=1650):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ShapeNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            augment(body[j], i, rng)
            for i, j in enumerate(rng.integers(len(body), size=13))
        ]
        for _ in range(3):
            batch.append(
                (
                    tiles[rng.integers(len(tiles)), rng.integers(tiles.shape[1])],
                    batch[0][1],
                )
            )
        x, y = map(np.stack, zip(*batch))
        pred = model(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval()


def density(mask):
    """Fraction of the minimum-area rectangle occupied by the proposal."""
    points = cv.findNonZero(np.uint8(mask))
    if points is None:
        return 0.0
    width, height = cv.minAreaRect(points)[1]
    return float(mask.sum() / ((width + 1) * (height + 1)))


class ZoneContext(ZoneSurface):
    @classmethod
    def learn(cls, train, validation, boxes, seed):
        self = cls()
        self.regions = windows(boxes, train[0].shape[:2])
        body, tiles = components(train, self.regions)
        if len(body) < 16:
            return None
        self.model = fit(body, tiles, seed)
        self.limit = max(self.response(im)[0] for im in validation)
        # Separate compact insertions from complete copies of the normal part.
        self.compact = (1 + np.quantile([density(m) for _, _, m, _ in body], 0.95)) / 2
        return self

    def refine(self, image, inventory, support):
        candidate = self.predict(image)
        if candidate is None or not candidate.any():
            return None
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(candidate))
        selected = labels == (1 + np.argmax(stats[1:, 4]))
        # Measure before opening. Eroding a thin extension can make a normal
        # component appear artificially compact.
        if density(selected) <= self.compact:
            return None
        typical = np.median(support.typical)
        if not inventory.any():
            foreground, _ = support.observe(image)
            # Only add a local mark when it lies on the observed component.
            if foreground[selected].mean() < 0.8 or selected.sum() > 0.25 * typical:
                return None
            return selected
        if inventory[selected].mean() < 0.5:
            return None
        # A thin connection can join the insertion to an ordinary part.
        width = max(1, round(np.sqrt(typical) * 0.2)) | 1
        opened = cv.morphologyEx(
            np.uint8(selected), cv.MORPH_OPEN, np.ones((width, width), "uint8")
        )
        if not opened.any():
            return None
        _, labels, stats, _ = cv.connectedComponentsWithStats(opened)
        core = labels == (1 + np.argmax(stats[1:, 4]))
        if core.sum() < 0.25 * typical:
            return None
        return cv.dilate(np.uint8(core), np.ones((5, 5), "uint8")) > 0
