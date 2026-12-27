"""Find short breaks where a learned rim changes unusually fast."""

from dataclasses import dataclass

import numpy as np
import torch

from .mobile_sector import probabilities, project
from .mobile_sector import train as train_gaps
from .motif_damage import MotifDamage
from .site_route import discover_route

SPANS = (5, 6, 7, 8, 9)


def contrast(z):
    """Strongest change in the radial profile, wrapping across angle zero."""
    return np.stack(
        [np.linalg.norm(z - np.roll(z, d, axis=-2), axis=-1).max(-1) for d in SPANS], -1
    )


def candidates(scores, limits):
    above = scores > limits
    return {
        **{str(d): above[:, i] for i, d in enumerate(SPANS)},
        "vote": above.sum(1) > len(SPANS) // 2,
    }


@dataclass
class Notch:
    model: MotifDamage
    nets: dict
    limits: np.ndarray

    @classmethod
    def learn(cls, train, val):
        if discover_route(train, val)[0] != "mobile":
            return None
        model = MotifDamage.learn(train, val, 42)
        if model is None:
            return None
        a, b = [
            np.stack([model.observe(im)[1][: model.count] for im in images])
            for images in (train, val)
        ]
        limits = np.maximum(contrast(a).max((0, 1)), contrast(b).max((0, 1)))
        with torch.random.fork_rng(devices=[]):
            nets = {"42": model.net, "7": train_gaps(a, 7)}
        return cls(model, nets, limits)

    def options(self, im):
        pts, z = self.model.observe(im)
        z = z[: self.model.count]
        flags = candidates(contrast(z), self.limits)
        if not any(v.any() for v in flags.values()):
            return
        lo, hi = self.model.bounds
        pad = (hi - lo) / 2
        for seed, net in self.nets.items():
            angles = probabilities(net, z) > 0.5
            for tag, selected in flags.items():
                mask = np.zeros(im.shape[:2], bool)
                for i in np.flatnonzero(selected):
                    mask |= project(mask.shape, pts[i], angles[i], (lo - pad, hi + pad))
                if mask.any():
                    yield seed, tag, mask

    def refine(self, im, old, seed):
        if old.any():
            return old
        return next(
            (m for s, t, m in self.options(im) if s == str(seed) and t == "vote"), old
        )
