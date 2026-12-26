"""Look for displaced material independently of the final component vote."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .compact_interior import enclosed
from .mobile_parts import RingSearch
from .patch_break import align, fit, patches, score, vote
from .patch_deformation import learn


def responses(maps):
    return np.stack(
        [score(maps), np.maximum(maps - 0.5, 0).sum((1, 2)), (maps > 0.5).sum((1, 2))],
        axis=1,
    )


def project(field, center, shape):
    x, y = center
    mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
    return cv.warpAffine(np.float32(field), mat, shape[::-1]) > 0.5


@dataclass
class InteriorContrast:
    normal: np.ndarray
    core: np.ndarray
    reference: np.ndarray
    limit: float

    @staticmethod
    def encode(tiles, core):
        x = tiles[:, ~core].astype("f")
        x -= x.mean(1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1)

    @classmethod
    def learn(cls, template, tiles, held):
        hole = enclosed(template)
        if not hole.any():
            return None
        depth = cv.distanceTransform(np.uint8(hole), cv.DIST_L2, 5)
        core = depth > 0.5 * depth.max()
        limit = max(float(x[:, core].std(1).max()) for x in (tiles, held))
        return cls(tiles, core, cls.encode(tiles, core), limit)

    def estimate(self, tile):
        if tile[self.core].std() <= self.limit:
            return None
        similarity = self.reference @ self.encode(tile[None], self.core)[0]
        neighbors = np.argsort(-similarity)[: round(np.sqrt(len(self.normal)))]
        expected = np.uint8(np.median(self.normal[neighbors], axis=0))
        return enclosed(expected)


@dataclass
class ShapeAlarm:
    search: object
    template: np.ndarray
    net: object
    limits: np.ndarray
    interior: InteriorContrast | None

    @classmethod
    def learn(cls, train, val, seed):
        search = RingSearch.learn(train)
        if search is None:
            return None
        template, tiles = fit(patches(train, [search.locate(im) for im in train]))
        with torch.random.fork_rng(devices=[]):
            net = learn(tiles, seed)
        if net is None:
            return None
        held, _ = align(patches(val, [search.locate(im) for im in val]), template)
        limits = responses(vote(net, np.concatenate([tiles, held]))).max(0)
        return cls(
            search, template, net, limits, InteriorContrast.learn(template, tiles, held)
        )

    def proposals(self, im):
        points = self.search.locate(im)
        z, d = align(patches([im], [points]), self.template)
        maps = vote(self.net, z)
        values = responses(maps)
        for j, tile in enumerate(z):
            center = points[j, :2] + d[j]
            if values[j, 0] > self.limits[0]:
                yield "bend", project(maps[j], center, im.shape[:2])
            if self.interior is not None:
                hole = self.interior.estimate(tile)
                if hole is not None:
                    yield "interior", project(hole, center, im.shape[:2])

    def predict(self, im):
        result = np.zeros(im.shape[:2], bool)
        for _, mask in self.proposals(im):
            result |= mask
        return result


class ShapeInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .shift_empty import ShiftEmptyInspector

        prior = ShiftEmptyInspector.learn(train, val, seed)
        return cls(
            prior,
            ShapeAlarm.learn(train, val, seed) if prior.route == "mobile" else None,
        )

    def predict(self, im):
        mask = self.prior.predict(im)
        if self.model is None or mask.any():
            return mask
        return self.model.predict(im)
