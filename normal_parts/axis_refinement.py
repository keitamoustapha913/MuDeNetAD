"""Refine directed fragments with the centerline of their surviving material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .axis_backdrop import AxisBackdrop, curves
from .axis_completion import Pose, grid, intensity
from .terminal_completion import local_direction, project


def fitted_line(z, keep):
    y, x = np.mgrid[: z.shape[0], : z.shape[1]]
    mass = z.sum(0)
    usable = keep & (mass > 0)
    if usable.sum() < 3:
        return np.zeros(2)
    positions = (z * (y - len(z) // 2)).sum(0) / mass.clip(1e-6)
    return np.polyfit((x[0] - z.shape[1] // 2)[usable], positions[usable], 1)


def refine(atlas, im, p, old):
    pose = atlas.recover(im, p)
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    if p.spread[1] < 0.6 * atlas.size[1]:
        local = local_direction(atlas, im, p)
        if pose.axis @ local >= 0:
            return old
        # The near segment locates the axis when the far side is occluded.
        pose = Pose(p.center - local * atlas.size[1], local, p.spread, p.area)
        view = pose.crop(im, r)
        lum = intensity(view)
        weights = (lum - 40).clip(0, 100) * (abs(y) <= 3)
        slope, bias = fitted_line(
            weights, (x[0] >= atlas.start + 2) & (x[0] <= atlas.start + 7)
        )
        correction = np.clip(slope, -0.25, 0.25)
        anchor = atlas.start + 4
        shift = correction * (x - anchor) + np.clip(bias + slope * anchor, -3, 3)
        mask = (atlas.reference @ atlas.color > 0.14) & (x < atlas.size[0] * 1.3)
    else:
        view = pose.crop(im, r)
        val = view @ atlas.color
        if (
            np.mean(
                val[
                    (abs(y) < atlas.size[0])
                    & (x > atlas.start * 0.7)
                    & (x < atlas.start)
                ]
            )
            > 0.4
        ):
            return old
        weight = np.clip(val - 0.2, 0, 0.65) * (abs(y) < atlas.size[0] * 1.6)
        slope, bias = fitted_line(
            weight, (x[0] > -atlas.start * 0.55) & (x[0] < atlas.start * 0.25)
        )
        shift = np.clip(slope, -0.055, 0.055) * x + np.clip(bias, -1, 1)
        # Reconstruct the missing side only. A complete remaining
        # transverse end should not leave a second residual.
        mask = pose.crop(np.uint8(old) * 255, r) > 127
        mask &= x > 0
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    mapping = grid(
        [2 * r, r], pose.axis * [1, -1], xx - pose.center[0], yy - pose.center[1]
    )
    offsets = cv.remap(np.float32(shift), mapping, None, cv.INTER_LINEAR)
    mapping[..., 1] -= offsets
    result = cv.remap(np.uint8(mask) * 255, mapping, None, cv.INTER_LINEAR) > 110
    return result if result.any() else old


def curved_region(atlas, p, im):
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -2 * r : 2 * r + 1]
    lum = intensity(p.crop(im, r))
    k = round(atlas.size[0]) + 2
    lum[abs(y) > k] = 0
    peak = lum.max(0)
    weights = (lum - 0.7 * peak).clip(0, 120)
    weights *= abs(y + r - lum.argmax(0)) <= 2
    slope, bias = fitted_line(
        weights, (x[0] > atlas.start + 2) & (x[0] < atlas.end - 3)
    )
    mask = (
        (x >= atlas.start)
        & (x < atlas.end)
        & (abs(y - (x * slope + bias) * 0.65) < 2.5)
    )
    return project(atlas, p, mask, im.shape)


@dataclass
class AxisRefinement:
    prior: AxisBackdrop

    @classmethod
    def learn(cls, train, val, seed=42):
        return cls(AxisBackdrop.learn(train, val, seed))

    def masks(self, im):
        earlier = self.prior.masks(im)
        raw, prior = earlier["prior"], earlier["bend"]
        outputs = {"prior": prior, "visible": prior, "aligned": prior}
        if self.prior.reference is None:
            return outputs
        axis = self.prior.prior.prior.prior
        model = axis.model
        atlas = model.atlas
        if not raw.any():
            if prior.any():
                score, p = max(curves(atlas, im), key=lambda row: row[0])
                # Require at least one pixel beyond calibrated curvature.
                visible = (
                    prior if score > self.prior.limit + 1 else np.zeros_like(prior)
                )
                outputs["visible"] = visible
                outputs["aligned"] = (
                    curved_region(atlas, p, im) if visible.any() else visible
                )
            return outputs
        if axis.prior.predict(im).any():
            return outputs
        if not axis.predict(im).any():
            # A divider covering an intact end leaves almost no visible
            # background. Exposed missing material has some dark pixels.
            visible = raw if np.percentile(intensity(im)[raw], 10) < 45 else prior
            outputs["visible"] = outputs["aligned"] = visible
            return outputs
        p = min(atlas.candidates(im), key=lambda item: item.spread[1])
        if p.spread[1] >= model.short:
            return outputs
        # A stationary edge can overlap the missing footprint. Preserve
        # the near side when exclusion would discard most of the prediction.
        visible = raw if prior.sum() < raw.sum() * 0.4 else prior
        outputs["visible"] = visible
        outputs["aligned"] = refine(atlas, im, p, visible)
        return outputs

    def predict(self, im):
        return self.masks(im)["aligned"]
