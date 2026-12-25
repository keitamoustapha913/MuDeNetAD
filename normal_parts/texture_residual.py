"""Find texture unexplained by the recurring components of a mobile scene."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_texture import features, strongest, train_texture
from .moving_surplus import standardize
from .paired_direction import sample
from .paired_extent import adjust, lengths
from .surplus_views import project


def oriented(image, row, length):
    """Match the entire aligned appearance and refine the winning centerlines."""
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    views, grid = sample(image, row[:2], length.radius, angles, compact=False)
    similarity = np.einsum(
        "ijkl,nkl->ijn", standardize(views), length.surplus.templates
    )
    labels = similarity.max(1).argmax(1)
    index = np.arange(2), similarity.max(2).argmax(1)
    refined = adjust(views[index], grid[index], length.model.expected[labels])
    return refined, labels


def support(image, row, length, *, local=False):
    if local:
        views, grid, _ = length.observe(image, row)
        sizes = lengths(length.model.net, views[None])[0]
        labels = abs(sizes[:, None] - length.model.expected).argmin(-1)
    else:
        grid, labels = oriented(image, row, length)
    return np.logical_or.reduce(
        [
            project(g, length.surplus.masks[k], image.shape[:2])
            for g, k in zip(grid, labels, strict=True)
        ]
    )


def hull(mask):
    if not mask.any():
        return mask
    points = cv.findNonZero(np.uint8(mask))
    return cv.fillConvexPoly(np.uint8(mask), cv.convexHull(points), 1) > 0


@dataclass
class TextureResidual:
    mobile: object
    net: torch.nn.Module
    interior: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, detector, mobile, seed, *, steps=650):
        length = mobile.length
        if length is None or length.surplus is None or mobile.types is None:
            return None
        radius = round(length.radius)
        interior = (
            cv.erode(np.uint8(mobile.region), np.ones((2 * radius + 1,) * 2, "uint8"))
            > 0
        )
        if not interior.any():
            return None

        def example(im):
            row = np.column_stack(detector.locate(im))
            return np.dstack([features(im)[0], support(im, row, length)])

        data = np.stack([example(im) for im in train])
        with torch.random.fork_rng(devices=[]):
            net = train_texture(data, seed, steps=steps)
        del data
        model = cls(mobile, net, interior, {})
        for im in val:
            for name, (score, _) in model.responses(
                im, np.column_stack(detector.locate(im))
            ).items():
                model.limits[name] = max(model.limits.get(name, 0), score)
        return model

    def responses(self, im, row):
        inputs, grad = features(im)
        length = self.mobile.length
        types = self.mobile.types
        centers = types.locate(types.search, types.center, im)
        masks = {
            "local": support(im, row, length, local=True),
            "aligned": support(im, row, length),
            "neural": cv.resize(self.net.raw(inputs), im.shape[1::-1]) > 0,
        }
        results = {}
        for name, active in masks.items():
            for point in centers[:-1]:
                cv.circle(
                    active.view("uint8"),
                    tuple(np.rint(point[:2]).astype(int)),
                    len(types.template) // 2,
                    1,
                    -1,
                )
            width = 7 if name == "neural" else 13
            valid = self.interior & (
                cv.dilate(np.uint8(active), np.ones((width, width), "uint8")) == 0
            )
            results[name] = strongest(valid & (grad > 12))
        return results

    def masks(self, im, row):
        return {
            name: hull(mask) if score > self.limits[name] else np.zeros_like(mask)
            for name, (score, mask) in self.responses(im, row).items()
        }
