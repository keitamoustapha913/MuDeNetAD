"""Use independent estimates of mask quality to review context-only proposals."""

import numpy as np

from .ring_exchange import fields, proposals, train_models
from .ring_revision import revise
from .ring_trust import Trust


def local_scores(im, models):
    a, b = fields(im, models).values()
    return [
        proposals(f, im.shape[:2])[0] for f in (a, b, (a + b) / 2, np.minimum(a, b))
    ]


def accept(old_area, area, q, limit, rule="quality_only"):
    if not old_area or q <= max(0.5, limit):
        return False
    # If q were exact Dice, at least q * area / (2 - q) pixels would
    # overlap the annotation. With estimated q this is only a proxy.
    supported = q * area > (2 - q) * old_area
    if rule == "size":
        return revise(old_area, area)
    if rule == "quality_only":
        return supported
    if rule != "supported":
        raise ValueError("Unknown decision rule")
    return supported and revise(old_area, area)


class ContextGain:
    """Wrap the inspector before material revision. No route is consulted."""

    def __init__(self, prior, train, val, starts=(42, 7, 13, 31)):
        if len(starts) != 4 or len(set(starts)) != 4:
            raise ValueError("Four different starts required")
        self.prior = prior
        self.local = train_models(train, (42, 7), widths=(16,))
        self.limits = np.max([local_scores(im, self.local) for im in val], axis=0)
        self.pairs = [Trust(train, val, seeds) for seeds in (starts[:2], starts[2:])]

    @property
    def route(self):
        return self.prior.route

    def predict(self, im):
        old = self.prior.predict(im)
        if not old.any() or np.any(local_scores(im, self.local) > self.limits):
            return old
        masks = []
        for pair in self.pairs:
            mass, q, mask = pair.propose(im)
            cut, qmax = pair.limits
            if mass <= cut or not accept(old.sum(), mask.sum(), q, qmax):
                return old
            masks.append(mask)
        return masks[0] if np.any(masks[0] & masks[1]) else old
