"""Learn foreign material by inserting transformed examples around a healthy inventory."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from moving_remainder import discover, ranks

from .mobile_copy import calibrate, outlines, responses, train_copy
from .motif_space import MotifSpace
from .patch_search import PatchSearch


class Inventory:
    @classmethod
    def learn(cls, train):
        search = PatchSearch.learn(train)
        if search is None:
            return None
        obj = cls()
        obj.space = MotifSpace(search, train)
        obj.region = obj.space.area
        samples = [obj.space.extract(im) for im in train]
        count = discover(ranks(samples))
        if not count:
            return None
        shapes = np.array(
            [
                [p[:3] for p in parts[:count]]
                for _, parts in samples
                if len(parts) >= count
            ]
        )
        obj.shape = np.median(shapes, axis=0)
        return obj

    def compact(self, im):
        mask = np.zeros(im.shape[:2], "B")
        for x, y, _ in self.space.search.locate(im)[:-1]:
            cv.circle(
                mask, (round(x), round(y)), round(self.space.radius * 1.25), 1, -1
            )
        return mask > 0

    def long_mask(self, im):
        pieces = self.space.extract(im)[1]
        mask = np.zeros(im.shape[:2], "B")
        if not pieces:
            return mask > 0
        shapes = np.array([p[:3] for p in pieces])
        costs = abs(np.log(shapes[None] / self.shape[:, None])).sum(2)
        for k, j in zip(*linear_sum_assignment(costs), strict=True):
            _, length, width, center, axis, _ = pieces[j]
            a, b = np.rint(
                center + np.array([-1, 1])[:, None] * axis * length * 0.45
            ).astype(int)
            cv.line(
                mask, tuple(a), tuple(b), 1, round(min(width, self.shape[k, 2]) * 1.15)
            )
        return mask > 0


class Added:
    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed):
        model = Inventory.learn(train)
        if model is None:
            return None
        obj = cls()
        obj.model = model
        obj.net = train_copy(train, model, seed)
        obj.limits = calibrate(model, obj.net, valid)
        return obj

    def options(self, im):
        for key, (mass, mask) in responses(self.model, self.net, im).items():
            if mass <= self.limits[key]:
                continue
            for i, v in enumerate(outlines(mask)):
                yield f"{key}_{i}", (mass / max(1, self.limits[key]), v)
