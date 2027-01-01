"""Measure support for regional alarms among normal patches near the same site."""

import cv2 as cv
import numpy as np

from context_density import fit, maps, project
from context_region import RegionRule, regions


def groups(field, rule):
    labels, mass = regions(field, rule.level)
    for i in np.flatnonzero(mass > 0):
        yield labels == i


class Support:
    def __init__(self, train):
        self.scale = train.std((0, 1, 2), unbiased=False).clamp_min(0.1).numpy()
        self.x = train.numpy() / self.scale

    def scores(self, view, mask):
        y, x = np.where(mask)
        z = view.numpy()[mask] / self.scale
        distances = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                a = self.x[
                    :,
                    np.clip(y + dy, 0, view.shape[0] - 1),
                    np.clip(x + dx, 0, view.shape[1] - 1),
                ]
                distances.append(np.sqrt(((a - z) ** 2).mean(-1)).min(0))
        d = np.stack(distances)
        return np.array([d[4].mean(), d.min(0).mean(), d[4].sum(), d.min(0).sum()])


class Peer:
    @classmethod
    def learn(cls, train, valid, seeds=(42, 7, 13, 29)):
        obj = cls()
        obj.support = Support(train)
        obj.models = []
        levels = []
        for seed in seeds:
            m = fit(train, seed, False)
            fields = np.stack(list(maps(m, valid)))
            rule = RegionRule(fields, True)
            obj.models.append((m, rule))
            levels.extend(
                obj.support.scores(v, mask)
                for v, f in zip(valid, fields, strict=True)
                for mask in groups(f, rule)
                if mask.sum() > 1
            )
        obj.limits = np.max(levels, axis=0).clip(1e-8)
        return obj

    def proposals(self, view, shape):
        masks = [rule.predict(next(maps(m, view[None]))) for m, rule in self.models]
        core = np.logical_and.reduce(masks)
        if not core.any():
            return
        union = np.logical_or.reduce(masks)
        _, labels = cv.connectedComponents(union.astype("uint8"))
        for label in np.unique(labels[core]):
            area = labels == label
            yield (
                self.support.scores(view, area) / self.limits,
                project(area, shape),
                project(core & area, shape),
            )
