"""Find unusually smooth material and learn the boundary from synthetic edits."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_reconstruction import describe, interiors, outline


def response(features, region):
    # Geometric mean of edge strengths at three scales.
    values = -np.log(features[region][:, [3, 8, 13]].clip(0.01)).mean(1)
    field = np.full(region.shape, values.min(), "f")
    field[region] = values
    return cv.blur(field, (5, 5))


def crop(image, point):
    y, x = point
    return cv.getRectSubPix(image, (96, 96), (float(4 * x + 2), float(4 * y + 2)))


def edit(patch, rng):
    mask = np.zeros(patch.shape[:2], "B")
    center = tuple(map(int, rng.integers(43, 54, 2)))
    axes = tuple(map(int, rng.integers(13, 32, 2)))
    angle = int(rng.integers(180))
    if rng.random() < 0.5:
        cv.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
    else:
        points = cv.boxPoints((center, tuple(2 * a for a in axes), angle))
        cv.fillConvexPoly(mask, np.rint(points).astype("i"), 1)
    color = patch[mask > 0].mean(0) + rng.normal(0, 30, 3)
    alpha = mask[..., None] * rng.uniform(0.65, 1)
    return np.uint8(np.clip(patch * (1 - alpha) + color * alpha, 0, 255)), mask


def inputs(patch):
    small = cv.resize(patch, (48, 48), interpolation=cv.INTER_AREA).astype("f")
    color = small[21:27, 21:27].mean((0, 1))
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    delta = abs(gray - cv.blur(gray, (3, 3)))
    y, x = np.ogrid[-24:24, -24:24]
    return np.dstack(
        [abs(small - color) / 40, np.log1p(delta), np.hypot(y, x) / 12]
    ).astype("f")


def train_boundary(train, regions, seed, steps=250):
    rng = np.random.default_rng(seed)
    sites = [np.argwhere(r) for r in regions]
    data = []
    for _ in range(512):
        positions = sites[rng.integers(len(sites))]
        point = positions[rng.integers(len(positions))]
        im = train[rng.integers(len(train))]
        patch, mask = edit(crop(im, point), rng)
        data.append(
            (
                inputs(patch),
                cv.resize(mask.astype("f"), (48, 48), interpolation=cv.INTER_AREA),
            )
        )
    x, y = [torch.from_numpy(np.stack(rows)) for rows in zip(*data)]
    x = x.permute(0, 3, 1, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(5, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )
        optim = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            i = torch.randint(len(x), (16,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[i])[:, 0], y[i])
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval()


@torch.no_grad()
def segment(net, image, point):
    x = torch.from_numpy(inputs(crop(image, point))).permute(2, 0, 1)
    logits = net(x[None])[0, 0].numpy()
    mask = cv.resize(logits, (96, 96)) > 0
    _, labels = cv.connectedComponents(mask.astype("B"))
    label = labels[48, 48]
    result = np.zeros(image.shape[:2], bool)
    if label:
        y, x = np.nonzero(labels == label)
        y += 4 * point[0] + 2 - 48
        x += 4 * point[1] + 2 - 48
        valid = (y >= 0) & (x >= 0) & (y < result.shape[0]) & (x < result.shape[1])
        result[y[valid], x[valid]] = True
    return result


@dataclass
class TextureLoss:
    regions: list[np.ndarray]
    limits: np.ndarray
    net: nn.Module | None

    @classmethod
    def learn(cls, parts, train, validation, seed, learned=True):
        if not len(train) or not len(validation):
            return None
        regions = list(interiors(parts, describe(train[0]).shape[:2]))
        if not regions:
            return None
        limits = np.full(len(regions), -np.inf)
        for images in (train, validation):
            for image in images:
                features = describe(image)
                limits = np.maximum(
                    limits, [response(features, r).max() for r in regions]
                )
        net = train_boundary(train, regions, seed) if learned else None
        return cls(regions, limits, net)

    def predict(self, image, prior):
        if prior.any():
            return prior
        features = describe(image)
        result = np.zeros_like(prior)
        for r, limit in zip(self.regions, self.limits, strict=True):
            f = response(features, r)
            mask = outline(f, r, limit)
            if mask is None:
                continue
            if self.net is None:
                result |= (
                    cv.resize(
                        mask.astype("B"),
                        prior.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
            else:
                result |= segment(
                    self.net, image, np.unravel_index(f.argmax(), f.shape)
                )
        return result
