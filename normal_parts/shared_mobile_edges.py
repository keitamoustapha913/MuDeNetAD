"""Learn normal opening sizes and terminal appearances in a mobile population."""

import numpy as np

from . import mobile_aperture as ring
from . import mobile_ends as ends
from .mobile_counts import gray_image
from .motif_space import gray


class Edges:
    @classmethod
    def learn(cls, train, valid, seed):
        a = np.stack([gray_image(im) for im in train])
        spec = ends.discover(a[:64])
        if spec is None or spec[0] < 0.6 or spec[1] != 1:
            return None
        raw = [gray(im) for im in train]
        held = [gray(im) for im in valid]
        obj = cls()
        obj.margin = ends.margins(a, raw, spec, radius_scale=2)
        if obj.margin is None:
            return None
        samples = [row for im in raw for row in obj.observe(im)]
        obj.ring = None
        if len(samples) >= 12:
            lo, hi = ring.bounds(samples)
            normal = [q for q in samples if lo < q[0] < hi]
            all_rows = samples + [q for im in held for q in obj.observe(im)]
            limit = max((s for r, s, *_ in all_rows if r <= lo), default=0.0)
            obj.limits = lo, max(hi, 1 + max(q[0] for q in all_rows)), limit
            if len(normal) >= 12:
                obj.ring = ring.train(normal, seed)
        obj.end = None
        found = ends.elongated(a, spec)
        if found is not None:
            level, obj.modes, pairs = found
            obj.ratio = ends.proportions(ends.templates(a, pairs), level)
            if obj.ratio is not None:
                obj.end = ends.fit_ends(
                    [list(ends.strips(im, obj.margin)) for im in raw], obj.modes, seed
                )
                if obj.end is not None:
                    obj.cut = max(
                        (
                            match[0]
                            for im in held
                            if (match := obj.match(im)) is not None
                        ),
                        default=0.0,
                    )
        return obj

    def observe(self, im):
        return ring.observe(im, ring.accessible(im, self.margin))

    def match(self, im):
        return ends.locate(
            list(ends.strips(im, self.margin)), self.end, self.modes, self.ratio
        )

    def options(self, image):
        im = gray(image)
        if self.ring is not None:
            row = ring.select(self.observe(im), *self.limits)
            if row is not None:
                r, s, _, _, z = row
                edge = ring.outer(r, z)
                for k, v in [
                    ("circle", edge),
                    ("contour", ring.contour(self.ring, z, edge)),
                ]:
                    mask = ring.paint(im.shape, row, v + 0.5)
                    if mask.any():
                        yield k, (float(s), mask)
        if self.end is not None:
            match = self.match(im)
            if match and match[0] > self.cut:
                for k, v in zip(
                    ("end", "both"),
                    ends.masks(im.shape, match, self.ratio),
                    strict=True,
                ):
                    if v.any():
                        yield k, (float(match[0]), v)


def select(prior, options, method="contour", terminals=True):
    if method in options:
        return method
    if terminals and "end" in options and (not prior or prior > 2 * options["end"][1]):
        return "end"
    return None


class MobileEdgeReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .patch_search import PatchSearch
        from .shared_scatter import ScatterReview

        prior = ScatterReview.learn(train, valid, seed)
        if PatchSearch.learn(train) is None:
            return cls(prior, None)
        return cls(prior, Edges.learn(train, valid, seed))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
