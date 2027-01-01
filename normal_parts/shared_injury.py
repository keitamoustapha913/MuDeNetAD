"""Recognize damage on recurring items from a mixture of simulated edits."""

import cv2 as cv
import numpy as np

from . import item_indent as dent
from . import item_peel as peel
from . import site_depression as dep
from . import surface_split as split


def mix(tile, rng):
    return (dep.depression, dent.indent, peel.peel, split.split)[rng.integers(4)](
        tile, rng
    )


def trainmix(bank, seed):
    return dep.injury.fit(bank, seed, steps=800, corrupt=mix)


def peak(z):
    return np.array([dep.injury.strongest(row)[0] for row in z])


def calibration(net, bank, seed):
    """Choose one outline setting per fit from edits on healthy held-out crops."""
    rng = np.random.default_rng(seed)
    tiles, targets = zip(*(mix(im, rng) for im in bank), strict=True)
    scores = dep.fields(net, np.stack(tiles), 1)
    totals = np.zeros(10)
    for row, target in zip(scores, targets, strict=True):
        strength, (_, y, x) = dep.injury.strongest(row)
        truth = cv.resize(target, (48, 48), interpolation=cv.INTER_AREA)
        for i in range(len(totals)):
            mask = peel.component(row[0], y, x, strength - (i + 1))
            totals[i] += 2 * truth[mask].sum() / max(1e-8, mask.sum() + truth.sum())
    return totals / len(bank)


class Injury:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        groups = list(dent.banks(train, valid))
        if not groups:
            return None
        self = cls()
        self.models = []
        for cell, params, bank, val in groups:
            net = trainmix(bank, seed)
            limits = [
                peak(dep.fields(net, tiles, params[0])).max() for tiles in (val, bank)
            ]
            curve = calibration(net, val, seed)
            self.models.append(
                (cell, params, net, limits, int(curve.argmax()) + 1, curve)
            )
        return self

    def options(self, image):
        masks = {}
        for cell, params, net, limits, drop, _ in self.models:
            bank, frames = dent.items.crops(image[None], cell, params)
            if not np.isfinite(frames).all():
                continue
            row = dep.fields(net, bank, params[0])[0]
            for key, limit, extent in [
                ("held", limits[0], drop),
                ("fixed", limits[0], 3),
                ("both", max(limits), drop),
            ]:
                mask = peel.project(row, frames[0], limit, extent, image.shape[:2])
                if mask.any():
                    masks[key] = mask | masks.get(key, False)
        yield from masks.items()


def choose(area, options, method="held"):
    return method if not area and method in options else None


class InjuryReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_continuity import ContinuityReview

        return cls(
            ContinuityReview.learn(train, valid, seed), Injury.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return dict(self.model.options(image)).get("held", prior)
