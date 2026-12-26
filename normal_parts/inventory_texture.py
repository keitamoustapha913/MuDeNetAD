"""Look for detail outside the supports of both learned mobile populations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mobile_texture import features, strongest, train_texture
from .moving_types import MovingTypes
from .paired_extent import adjust, lengths
from .surplus_views import project
from .texture_residual import hull


def supports(inventory, image):
    axis = inventory.axis
    row = np.column_stack(inventory.detector.locate(image))
    views, grid = axis.rank.observe(image, row, axis.pose.radius, axis.bounds[0])
    sizes = lengths(axis.endpoint, views[None])[0]
    kinds = np.abs(sizes[:, None] - axis.expected).argmin(1)
    corrected = adjust(views, grid, sizes)
    return np.logical_or.reduce(
        [
            project(coords, inventory.surplus.masks[k], image.shape[:2])
            for coords, k in zip(corrected, kinds, strict=True)
        ]
    )


def unexplained(detail, interior, covered, cutoff, width):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    outside = cv.dilate(np.uint8(covered), kernel) == 0
    return strongest(outside & interior & (detail > cutoff))


@dataclass
class InventoryTexture:
    inventory: object
    network: torch.nn.Module
    interior: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, inventory, train, val, seed):
        if inventory is None or inventory.surplus is None or inventory.axis is None:
            return None

        def example(im):
            return np.dstack([features(im)[0], supports(inventory, im)])

        data = np.stack([example(im) for im in train])
        if not data[..., 2].any():
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_texture(data, seed)
        del data
        extent = np.mean([inventory.compact.space.fields(im)[0] > 0 for im in val], 0)
        margin = len(inventory.compact.template) // 2
        interior = (
            cv.erode(np.uint8(extent > 0.5), np.ones((2 * margin + 1,) * 2, np.uint8))
            > 0
        )
        if not interior.any():
            return None
        model = cls(inventory, net, interior, {})
        samples = []
        for im in val:
            detail, coverage = model.fields(im)
            outside = interior & ~coverage["combined"]
            samples.append(detail[outside][::20])
        sample = np.concatenate(samples)
        if not sample.size:
            return None
        model.limits["cutoffs"] = [float(v) for v in np.quantile(sample, [0.99, 0.999])]
        for im in val:
            for name, (value, _) in model.responses(im).items():
                model.limits[name] = max(model.limits.get(name, 0), value)
        return model

    def fields(self, image):
        compact = self.inventory.compact
        inputs, detail = features(image)
        points = MovingTypes.locate(compact.search, compact.center, image)
        short = np.zeros_like(detail)
        for x, y, _ in points[:-1]:
            cv.circle(short, (round(x), round(y)), len(compact.template) // 2, 1, -1)
        neural = cv.resize(self.network.raw(inputs), detail.shape[::-1]) > 0
        ranked = supports(self.inventory, image)
        return detail, {
            "rank": ranked | (short > 0),
            "neural": neural | (short > 0),
            "combined": neural | ranked | (short > 0),
        }

    def responses(self, image):
        detail, coverage = self.fields(image)
        width = (len(self.inventory.compact.template) // 6) | 1
        return {
            f"{name}_{i}": unexplained(detail, self.interior, covered, t, width)
            for name, covered in coverage.items()
            for i, t in enumerate(self.limits["cutoffs"])
        }

    def masks(self, image):
        result = {}
        for name, (value, mask) in self.responses(image).items():
            if value > self.limits[name]:
                result[name] = hull(mask)
                result[name + "_closed"] = (
                    cv.morphologyEx(
                        np.uint8(mask), cv.MORPH_CLOSE, np.ones((9, 9), np.uint8)
                    )
                    > 0
                )
        return result
