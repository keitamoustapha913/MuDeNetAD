"""Estimate the missing portion of a partially visible recurring component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_axis_damage import axes, crops
from .site_stable_mass import bins


def direction(image, center, radius):
    angles = np.arange(360) * np.pi / 180
    units = np.stack([np.cos(angles), np.sin(angles)], 1)
    distance = np.arange(radius, round(2.5 * radius))
    grid = center + units[:, None, :] * distance[None, :, None]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    def ray(offset):
        points = grid + offset * units[:, None, ::-1] * [1, -1]
        return cv.remap(gray, points.astype("f"), None, cv.INTER_LINEAR).astype("f")

    contrast = ray(0) - np.maximum(ray(0.35 * radius), ray(-0.35 * radius))
    strength = contrast.clip(0, 100).mean(1)
    return units[strength.argmax()], strength.max()


def complete(template, remaining, center, unit, scale, shape):
    right = np.cumsum(template.sum(0)[::-1])[::-1]
    visible = template & (right <= remaining / scale**2)
    if not visible.any() or visible.sum() == template.sum():
        return None
    pos = np.column_stack(np.where(visible))[:, ::-1].mean(0)
    u = unit * scale
    v = u[::-1] * [1, -1]
    matrix = np.stack([u, v, center - pos[0] * u - pos[1] * v], 1)
    return cv.warpAffine((template & ~visible).astype("f"), matrix, shape[::-1]) > 0.5


@dataclass
class Fragment:
    template: np.ndarray
    background: np.ndarray
    scale: float
    appearance: np.ndarray | None = None

    @classmethod
    def learn(cls, train, mass, scale):
        all_masks = []
        appearances = []
        for im in train[::8]:
            p = axes(im, mass)
            if p is None:
                continue
            binary = (mass.weights[bins(im)] >= mass.threshold).astype("B") * 255
            b = crops(cv.cvtColor(binary, cv.COLOR_GRAY2BGR), p, scale)
            x = crops(im, p, scale)
            contrast = x[:, 14].astype("f") - x[:, [7, 21]].mean(1)
            flip = contrast[:, 7:30].mean(1) > contrast[:, -30:-7].mean(1)
            appearances.append(np.where(flip[:, None, None], x[:, ::-1, ::-1], x))
            all_masks.append(np.where(flip[:, None, None], b[:, ::-1, ::-1], b))
        if not all_masks:
            return None
        template = np.median(np.concatenate(all_masks), axis=0) > 127
        if not template.any():
            return None
        return cls(
            template,
            np.median(train[::10], axis=0).astype("B"),
            scale,
            np.median(np.concatenate(appearances), axis=0),
        )

    def predict(self, mass, image, prior, *, multiscale=True):
        expected = self.template.sum() * self.scale**2
        if prior.sum() < 2 * expected:
            return prior
        active = (mass.weights[bins(image)] >= mass.threshold) & prior
        n, labels, stats, centers = cv.connectedComponentsWithStats(active.astype("B"))
        if n < 2:
            return prior
        i = stats[1:, 4].argmax() + 1
        area = stats[i, 4]
        if area < 3 or not 0.2 * expected < area < 0.75 * expected:
            return prior
        center = centers[i]
        residual = cv.absdiff(image, self.background)
        unit, power = direction(residual, center, 14 * self.scale)
        if power < 20:
            if multiscale:
                radii = range(max(1, round(7 * self.scale)), round(14 * self.scale) + 1)
                unit, _ = max(
                    (direction(residual, center, r) for r in radii),
                    key=lambda result: result[1],
                )
                # A weak ray does not justify a single precise orientation.
                combined = np.zeros_like(prior)
                for angle in range(-30, 31, 5):
                    rotation = cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
                    proposal = complete(
                        self.template,
                        area,
                        center,
                        rotation @ unit,
                        self.scale,
                        prior.shape,
                    )
                    if proposal is not None:
                        combined |= proposal
                return combined if combined.any() else prior
            yy, xx = np.where(labels == i)
            a = np.linalg.eigh(np.cov(xx, yy))[1][:, 0]
            b = a[::-1] * [1, -1]
            candidates = np.stack([a, -a, b, -b])
            unit = candidates[np.argmax(candidates @ unit)]
        mask = complete(self.template, area, center, unit, self.scale, prior.shape)
        return prior if mask is None or not mask.any() else mask
