"""Calibrate peak strength only after applying the learned context decision."""

import torch

from .highlight_context import ContextCheck, confirmed, evaluate_context
from .luster import sums, votes


class Calibrated:
    def __init__(self, train, val, seeds):
        self.model = ContextCheck(train, val, seeds, hard=True)
        self.original = self.model.limits.get("average", 0.0)
        scores = [self.propose(im)[:2] for im in val]
        self.limit = max((mass for mass, z in scores if z > 0), default=0.0)
        self.limits = [self.original, self.limit, sum(z > 0 for _, z in scores)]

    @torch.no_grad()
    def propose(self, im):
        if not self.model.nets:
            return 0.0, 0.0, None
        a = votes(im, self.model.base.nets)["average"]
        mass = float(sums(a).max())
        if mass <= 0:
            return 0.0, 0.0, None
        z, body = evaluate_context(im, a, self.model.nets)
        if z is None:
            return mass, 0.0, None
        return mass, float(z.min()), body


class CalibratedPair:
    def __init__(self, train, val, starts):
        if len(starts) != 4 or len(set(starts)) != 4:
            raise ValueError("Four distinct starts required")
        self.models = [
            Calibrated(train, val, seeds) for seeds in (starts[:2], starts[2:])
        ]
        self.limits = [m.limits for m in self.models]

    def evaluate(self, im):
        props = [m.propose(im) for m in self.models]
        scores = [(mass, z) for mass, z, _ in props]
        result = {}
        for name in ("original", "limit"):
            options = [
                {"both": mask} if mass > getattr(m, name) and z > 0 else {}
                for m, (mass, z, mask) in zip(self.models, props, strict=True)
            ]
            result.update({name + "_" + k: v for k, v in confirmed(*options).items()})
        return result, scores


def reliable(scores, limits, odds=2):
    """Use unconditional calibration if either validation subset was empty."""
    from math import log

    column = 1 if all(count for _, _, count in limits) else 0
    return all(
        mass > cut[column] and z > log(odds)
        for (mass, z), cut in zip(scores, limits, strict=True)
    )


class CalibratedInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7, 13, 31)):
        from .scale_coherence import CoherenceInspector

        return cls(
            CoherenceInspector.learn(train, val, seed),
            CalibratedPair(train, val, starts),
        )

    def predict(self, im):
        old = self.prior.predict(im)
        if old.any():
            return old
        masks, scores = self.model.evaluate(im)
        if reliable(scores, self.model.limits):
            return masks.get("limit_primary", old)
        return old
