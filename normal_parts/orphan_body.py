"""Find detached-looking extensions independently of the landmark strength."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_texture import example, features, train_texture


def segments(field, radius):
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > 0))
    result = []
    for i in np.argsort(-stats[1:, 4]) + 1:
        if stats[i, 4] < radius**2 / 8:
            break
        points = np.column_stack(np.where(labels == i))[:, ::-1] * 2 + 0.5
        center = points.mean(0)
        axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
        z = (points - center) @ axis
        ends = center + np.outer([z.min(), z.max()], axis)
        result.append((len(points), ends))
    return result


def unmatched(lines, visible):
    left = list(lines)
    for position in visible:
        if not left:
            break
        costs = [np.linalg.norm(ends - position, axis=1).min() for _, ends in left]
        left.pop(int(np.argmin(costs)))
    return left[0] if left else (0, None)


def project(shape, ends, radius):
    mask = np.zeros(shape, np.uint8)
    for a, b in (ends, ends[::-1]):
        center = a + (a - b) * radius / np.linalg.norm(a - b)
        cv.circle(mask, tuple(np.rint(center).astype(int)), round(radius), 1, -1)
    return mask > 0


@dataclass
class OrphanBody:
    net: torch.nn.Module
    radius: float
    low: float
    high: float

    @classmethod
    def learn(cls, train, val, rows, held, radius, seed):
        data = np.stack(
            [
                example(im, row[:-1, :2], [], radius)
                for im, row in zip(train, rows, strict=True)
            ]
        )
        if not data[..., 2].any():
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_texture(data, seed)
        model = cls(net, radius, 0, 0)
        background = []
        true = []
        for image, row in zip(val, held, strict=True):
            lines = model.locate(image)
            background.append(unmatched(lines, row[:-1, :2])[0])
            true.append(unmatched(lines, row[:-2, :2])[0])
        model.low = float(np.quantile(background, 0.95))
        model.high = float(np.quantile(true, 0.05))
        return model

    def locate(self, image):
        return segments(self.net.raw(features(image)[0]), self.radius)

    def inspect(self, image, row):
        area, ends = unmatched(self.locate(image), row[:-2, :2])
        return area, ends
