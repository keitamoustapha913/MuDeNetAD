"""Calibrate connected regions of neural surprise on healthy photos."""

import cv2 as cv
import numpy as np

from context_density import fit, maps, observe, project


def groups(field, level):
    n, ids = cv.connectedComponents((field > level).astype("uint8"))
    pos = ids > 0
    idx = ids[pos]
    excess = field[pos].astype(float) - level
    peak = np.zeros(n)
    np.maximum.at(peak, idx, excess)
    mass = np.bincount(idx, weights=excess, minlength=n)
    area = np.bincount(idx, minlength=n).clip(1)
    return ids, np.stack([peak, mass, mass / np.sqrt(area)])


class Regional:
    def __init__(self, fields, q=0.995):
        self.level = float(np.quantile(fields, q))
        self.limits = np.max([groups(f, self.level)[1].max(1) for f in fields], axis=0)

    def options(self, field):
        ids, scores = groups(field, self.level)
        peak, mass, scaled = scores > self.limits[:, None]
        return {
            name: keep[ids]
            for name, keep in [
                ("peak", peak),
                ("mass", mass),
                ("scaled", scaled),
                ("both", peak & scaled),
                ("either", peak | scaled),
            ]
        }

    @classmethod
    def train(cls, train, valid, seed):
        model = fit(train, seed, False)
        review = cls(np.stack(list(maps(model, valid))))
        review.model = model
        return review

    def refine(self, image, prior, method):
        if prior.any():
            return prior
        field = next(maps(self.model, observe(image)[None]))
        return project(self.options(field)[method], prior.shape)


class Spatial:
    """Compare surprise to normal peaks around the same location."""

    def __init__(self, model, train, valid):
        self.model = model
        high = np.maximum.reduce(list(maps(model, train)))
        fields = np.stack(list(maps(model, valid)))
        self.level = float(np.quantile(fields, 0.995))
        self.peak = float(fields.max())
        self.global_peak = max(float(high.max()), self.peak)
        self.ceilings = {}
        for size in (1, 9, 33):
            ceiling = cv.dilate(high, np.ones((size, size), "uint8"))
            # Hold out the validation photos when estimating the spatial reference.
            excess = float((fields - ceiling).max())
            self.ceilings[size] = (ceiling, max(0.0, excess))

    def options(self, field):
        from context_density import select

        yield "expanded", select(field, self.global_peak, self.level)
        _, ids = cv.connectedComponents((field > self.level).astype("uint8"))
        for size, (ceiling, extra) in self.ceilings.items():
            novel = (field - ceiling > extra) & (field > self.level)
            for name, peaks in [
                ("local", novel),
                ("strict", novel & (field > self.peak)),
            ]:
                accepted = np.zeros(ids.max() + 1, bool)
                accepted[ids[peaks]] = True
                accepted[0] = False
                yield name + str(size), accepted[ids]

    def refine(self, image, prior, method):
        if prior.any():
            return prior
        field = next(maps(self.model, observe(image)[None]))
        return project(dict(self.options(field))[method], prior.shape)


class SurfaceCascade:
    """Preserve inventory alarms and check position before collection appearance."""

    def __init__(self, train, valid, seed):
        from context_density import calibrate

        self.local = fit(train, seed, True)
        self.thresholds = calibrate(self.local, valid)
        self.surface = Spatial(fit(train, seed, False), train, valid)

    def refine(self, image, prior):
        from context_density import select

        if prior.any():
            return prior
        field = next(maps(self.local, observe(image)[None]))
        mask = select(field, *self.thresholds)
        if mask.any():
            return project(mask, prior.shape)
        return self.surface.refine(image, prior, "expanded")
