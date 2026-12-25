"""Learn surface relief from local changes to the shading of normal objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .discontinuity import SurfaceNet


def dent(image, rng):
    """Approximate uneven illumination from a randomized height field."""
    n = len(image)
    y, x = np.indices((n, n), dtype="f") - rng.uniform(
        n * 0.25, n * 0.75, (2, 1, 1)
    ).astype("f")
    a = rng.uniform(-np.pi, np.pi)
    long = rng.uniform(6, 21)
    short = rng.uniform(2, long)
    u = (x * np.cos(a) + y * np.sin(a)) / long
    v = (y * np.cos(a) - x * np.sin(a)) / short
    rough = cv.resize(rng.standard_normal((12, 12)).astype("f"), (n, n))
    d = np.hypot(u, v + u * u * rng.uniform(-0.6, 0.6)) + rough * rng.uniform(0, 0.15)
    depth = cv.GaussianBlur(
        np.float32(np.clip(1 - d * d, 0, 1)), (5, 5), rng.uniform(0.4, 1.3)
    )
    light = rng.uniform(-np.pi, np.pi)
    slope = cv.Sobel(depth, cv.CV_32F, 1, 0) * np.cos(light) + cv.Sobel(
        depth, cv.CV_32F, 0, 1
    ) * np.sin(light)
    shading = depth * rng.uniform(-0.85, 0.3) + slope * rng.uniform(0.06, 0.6)
    delta = depth[..., None] * rng.normal(0, 12, 3) + shading[..., None] * (
        image.astype("f") + 32
    )
    return (image + delta).clip(0, 255).astype("uint8"), np.clip(depth * 3, 0, 1)


class ReliefNet(SurfaceNet):
    def __init__(self, channels=3):
        super().__init__(channels * 2)

    def logits(self, x):
        rgb = x.permute(0, 3, 1, 2).float()
        local = torch.nn.functional.avg_pool2d(rgb, 9, 1, 4, count_include_pad=False)
        detail = ((rgb - local) * 6 + 128).clamp(0, 255).permute(0, 2, 3, 1)
        return super().logits(torch.cat([x, detail], dim=-1))


def crops(image, points, radius):
    """Use the same object size during learning and prediction."""
    side = max(4, round(radius) * 2)
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(image, (side, side), tuple(np.float32(point[:2]))),
                (128, 128),
            )
            for point in points
        ]
    )


@torch.no_grad()
def response(model, views):
    values = model(torch.from_numpy(views)).numpy()
    return np.stack([cv.blur(field, (5, 5)) for field in values])


def project(mask, point, radius, shape):
    scale = max(2, round(radius)) / 32
    x, y = point[:2]
    transform = np.float32([[scale, 0, x - scale * 31.5], [0, scale, y - scale * 31.5]])
    return cv.warpAffine(np.float32(mask), transform, shape[::-1]) > 0.5


def viewscores(model, views):
    fields = [
        np.rot90(response(model, np.rot90(views, k, (1, 2)).copy()), -k, (1, 2))
        for k in range(4)
    ]
    return np.stack([fields[0], np.mean(fields, axis=0)])


INTERIOR = np.hypot(*(np.indices((64, 64)) - 31.5)) < 27


def peaks(scores):
    return scores[:, :, INTERIOR].max(axis=(1, 2))


def recover(fields, points, radius, shape, limit):
    mask = np.zeros(shape, bool)
    for field, point in zip(fields, points, strict=True):
        seeds = (field > limit) & INTERIOR
        if not seeds.any():
            continue
        _, labels = cv.connectedComponents(np.uint8(field > min(limit, 0)))
        support = np.isin(labels, np.unique(labels[seeds]))
        distance = cv.distanceTransform(np.uint8(~seeds), cv.DIST_L2, 5)
        mask |= project(support & (distance <= 10), point, radius, shape)
    return mask


@dataclass
class SurfaceRelief:
    detector: object
    radius: float
    model: ReliefNet
    limits: np.ndarray

    @classmethod
    def learn(cls, detector, train, val, seed):
        # The landmark network estimates radius on a 96-pixel thumbnail.
        radius = float(detector.radius) * max(train.shape[1:3]) / 96
        data = np.concatenate(
            [crops(im, detector.locate(im)[0][:-1], radius) for im in train]
        )
        model = ReliefNet.learn(data, seed, steps=1100, damage=dent, clean_every=3)
        held = np.stack(
            [
                peaks(viewscores(model, crops(im, detector.locate(im)[0][:-1], radius)))
                for im in val
            ]
        )
        return cls(detector, radius, model, np.quantile(held, [1, 0.97], axis=0))

    def masks(self, image):
        points = self.detector.locate(image)[0][:-1]
        scores = viewscores(self.model, crops(image, points, self.radius))
        return {
            key: recover(
                scores[j], points, self.radius, image.shape[:2], self.limits[i, j]
            )
            for key, (i, j) in MODES.items()
        }


MODES = {
    "single": (0, 0),
    "rotated": (0, 1),
    "single97": (1, 0),
    "rotated97": (1, 1),
}
