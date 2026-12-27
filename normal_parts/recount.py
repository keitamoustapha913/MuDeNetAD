"""Recount familiar moving parts before accepting an empty inspection."""

import numpy as np

from .motif_damage import MotifDamage, features
from .motif_space import MotifSpace
from .patch_search import PatchSearch


def accept(stats, prior, mode="full"):
    changed, weak, extra, novel = stats
    if prior or not changed:
        return False
    if mode == "counts":
        return True
    if mode == "support":
        return weak >= 0 and extra <= 0
    if mode == "full":
        return weak >= 0 and extra <= 0 and novel <= 0
    raise ValueError(mode)


class Recount:
    def __init__(self, model, space):
        self.model = model
        self.space = space

    @classmethod
    def learn(cls, train, val, seed):
        search = PatchSearch.learn(train)
        if search is None:
            return None
        model = MotifDamage.from_search(search, train, val, seed)
        if model is None:
            return None
        return cls(model, MotifSpace(search, train))

    def measure(self, image):
        m = self.model
        points, z = m.observe(image)
        codes = features(z[:-1])
        labels, _ = m.types.identify(codes[None])
        counts = np.bincount(labels[0], minlength=len(m.types.expected))
        return [
            bool(np.any(counts != m.types.expected)),
            float(points[-2, 2] - m.floor),
            float(points[-1, 2] - m.spare),
            float(m.bank.query(codes)[0].max() - m.distance),
        ]

    def predict(self, image, prior):
        if prior.any() or not accept(self.measure(image), 0):
            return prior
        return self.space.extract(image)[0]
