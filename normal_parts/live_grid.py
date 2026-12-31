"""Inspect a repeated array learned from healthy images, one photo at a time."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import grid_contrast as contrast
from . import grid_extension as extension
from . import grid_fragment as fragment
from . import grid_instances as instances
from . import grid_material as material
from . import grid_path as path
from . import grid_residual as residual
from . import grid_rim as rim


def shrink(image):
    scale = 320 / max(image.shape[:2])
    return cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


def restore(mask, shape):
    return cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def fit_detail(train, valid, seed):
    grid = fragment.normal_grid(train)
    if grid is None:
        return None
    xy, bank, model = grid
    color = residual.color_model(bank, model[0])
    views = [d for d in model[2] if not d[0]]
    area, limit = residual.calibrate((train, valid), xy, color)
    healthy = [
        contrast.strongest(im, xy, color)[:2]
        for group in (train, valid)
        for im in group
    ]
    limits = [
        max(0.4 * int(model[0].sum()), max(a[0] for a, _ in healthy)),
        1.25 * max(b[0] for _, b in healthy),
    ]
    ext = extension.fit_extension(train, valid, xy, model, seed)
    axis = path.fit_path(train, valid, xy, model)
    geo = extension.geometry(model)
    ends = [[], []]
    if geo is not None:
        for group in (train, valid):
            for _, side, value, _ in rim.widths(group, xy, geo, model[0]):
                ends[side].append(value)
    widths = [0.98 * min(a) if a else 0 for a in ends]

    def predict(im, mask, broken):
        batch = im[None]
        shape = tuple(2 * d for d in im.shape[:2])
        if ext is not None and not mask.any():
            geometry, net, threshold, _ = ext
            hit = extension.score_batch(
                extension.samples(batch, xy, geometry), net
            ).get(0)
            if hit is not None and hit[0] > threshold:
                mask = restore(
                    extension.masks_for(hit[1], hit[2], shape)[-1], mask.shape
                )
        extra = residual.predict(im, xy, views, area, limit, color)
        if extra is not None:
            mask = restore(extra[-1][-1], mask.shape)
        weak = contrast.predict(im, xy, color, model, limits)
        if weak is not None and (weak[0] == "shape" or not mask.any()):
            mask = restore(weak[-1][-1], mask.shape)
        if geo is not None:
            if broken is not None and np.array_equal(
                mask, restore(broken[1], mask.shape)
            ):
                mask = restore(rim.clip(im, xy, *broken), mask.shape)
            elif not mask.any():
                for _, side, value, M in rim.widths(batch, xy, geo, model[0]):
                    if value < widths[side]:
                        mask = restore(
                            rim.end_mask(model[0], side, M, shape), mask.shape
                        )
        if axis is not None:
            bent = path.proposals(batch, xy, model, axis).get(0)
            if bent is not None:
                mask = restore(bent[-1][-1], mask.shape)
        return mask

    return predict


@dataclass
class Grid:
    occupancy: tuple | None
    appearance: tuple | None
    fragments: tuple | None
    detail: object

    @classmethod
    def learn(cls, root, seed):
        loader = fragment.grid_loader(root, None, None)
        if loader is None:
            return None
        load = loader[1]
        train, valid = load("train"), load("val")
        return cls(
            instances.fit(train, valid, seed),
            material.fit(train, valid, seed),
            fragment.fit(train, valid, seed),
            fit_detail(train, valid, seed),
        )

    def predict(self, image, prior=None):
        if (
            image.ndim != 3
            or image.shape[-1] != 3
            or image.dtype != np.uint8
            or max(image.shape[:2]) != 640
        ):
            raise ValueError("Expected uint8 BGR with a 640-pixel long edge")
        if prior is None:
            prior = np.zeros(image.shape[:2], bool)
        if prior.dtype != np.bool_ or prior.shape != image.shape[:2]:
            raise ValueError("Expected a matching boolean mask")
        im = shrink(image)
        mask = prior
        if self.occupancy is not None:
            proposal = self.occupancy[0](im)[-1]
            if proposal.any():
                mask = restore(proposal, prior.shape)
        if self.appearance is not None:
            result = self.appearance[0](im, image)
            if result is not None:
                _, score, options = result
                mask = restore(options[int(score > 0.5)], prior.shape)
        broken = None
        if self.fragments is not None:
            xy, model, net, limit, _ = self.fragments
            match = fragment.search(im[None], xy, model).get(0)
            if match is not None and match[0] > limit:
                decoded = fragment.predict(im, model, match, net)[-1][1]
                broken = (match[1], decoded)
                mask = restore(decoded, prior.shape)
        return mask if self.detail is None else self.detail(im, mask, broken)
