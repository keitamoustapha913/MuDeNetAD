"""Reconstruct incomplete parts at recurring sites using a learned directed template."""

from dataclasses import dataclass

import numpy as np

from .axis_backdrop import curvature
from .axis_completion import Atlas, Completion
from .axis_refinement import curved_region, refine
from .terminal_completion import ends, fragment, missing_end


@dataclass
class Directed:
    names = (
        "site_body",
        "site_straight",
        "site_direction",
        "site_aligned",
        "site_ends",
        "site_bend",
    )
    model: Completion
    tip: np.ndarray
    bend: float

    @classmethod
    def learn(cls, fixed, train, val, seed):
        if fixed is None or not len(train) or not len(val):
            return None
        atlas = Atlas.learn(train, fixed.table, len(fixed.typical))
        model = Completion.from_atlas(train, val, atlas, seed)
        if model is None:
            return None
        return cls.calibrate(model, val)

    @classmethod
    def calibrate(cls, model, val):
        atlas = model.atlas
        measurements = []
        for im in val:
            for p in atlas.candidates(im):
                view = p.crop(im, atlas.r)
                scores = [score for score, _ in ends(atlas, view)]
                measurements.append([*scores, curvature(atlas, view)])
        if not measurements:
            return None
        limits = np.max(measurements, axis=0)
        return cls(model, limits[:2], limits[2])

    def options(self, im, prior):
        atlas = self.model.atlas
        # Preserve substantial inventory and material alarms.
        if prior.sum() > 1.5 * atlas.size.prod():
            return [prior] * len(self.names)
        return self.review(im, prior, self.model.observe(im))

    def review(self, im, prior, rows):
        atlas = self.model.atlas
        out = [prior] * len(self.names)
        if len(rows) != atlas.count:
            return out
        length, _, p, _ = min(rows, key=lambda a: a[0])
        if length < self.model.short:
            body = atlas.missing(im, atlas.recover(im, p))
            aligned = refine(atlas, im, p, fragment(atlas, im, p, body))
            return [body] * 3 + [aligned] * 3
        _, strength, p, view = min(rows, key=lambda a: a[1])
        if strength < self.model.weak * 0.75:
            straight = self.model.extension(im, p, view, False)
            neural = self.model.extension(im, p, view, True)
            return [prior, straight] + [neural] * 4
        best = 1.0
        for _, _, p, view in rows:
            for i, (score, delta) in enumerate(ends(atlas, view)):
                ratio = score / max(1, self.tip[i] + atlas.size[0])
                if ratio > best:
                    best = ratio
                    out[-1] = out[-2] = missing_end(
                        atlas, p, 2 * i - 1, delta, im.shape
                    )
        if best == 1:
            score, p = max(
                ((curvature(atlas, v), p) for _, _, p, v in rows), key=lambda a: a[0]
            )
            if score > self.bend + 1:
                out[-1] = curved_region(atlas, p, im)
        return out
