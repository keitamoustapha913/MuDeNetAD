"""Predict the outline and direction of an object within each learned slot."""

from dataclasses import dataclass

import numpy as np

from .axis_completion import Atlas, Completion, train_direction
from .constellation import discover, measurements, regions


@dataclass
class SlotSurface:
    model: Completion
    labels: np.ndarray
    cut: float
    mass: float

    @classmethod
    def learn(cls, train, val, seed):
        found = discover(train)
        if found is None:
            return None
        centers, cut = found
        labels = regions(train.shape[1:3], centers)
        rgb = np.indices((32, 32, 32)).reshape(3, -1) * 8 + 4
        atlas = Atlas.learn(
            train, (np.ptp(rgb, axis=0) > cut).astype("f"), len(centers)
        )
        if atlas is None:
            return None
        fit = train_direction(atlas, train, seed)
        if fit is None:
            return None
        model = Completion(atlas, *fit, 0, 0)
        rows = [model.observe(im) for im in val]
        if not rows or any(len(row) != atlas.count for row in rows):
            return None
        model.short = min(r[0] for rr in rows for r in rr)
        model.weak = min(r[1] for rr in rows for r in rr)
        mass = np.median(
            [measurements(im, cut, labels, atlas.count)[0][:, 0] for im in train[::5]]
        )
        if mass <= 0:
            return None
        return cls(model, labels, cut, float(mass))

    def options(self, im):
        # A missing entire object or a surplus calls for inventory reasoning.
        x, _, _ = measurements(im, self.cut, self.labels, self.model.atlas.count)
        ratio = x[:, 0] / self.mass
        if ratio.min() < 0.25 or ratio.max() > 1.4:
            return {}
        body, straight, net = self.model.masks(im)
        if body.any():
            return {"body": body}
        if straight.any() or net.any():
            return {"straight": straight, "neural": net}
        return {}

    def predict(self, im, prior):
        opts = self.options(im)
        sizes = {k: int(m.sum()) for k, m in opts.items()}
        return opts.get(choose(sizes, int(prior.sum())), prior)


def choose(sizes, prior, mode="replace"):
    if mode == "before":
        return None
    if sizes.get("body"):
        return "body"
    if mode == "body" or (prior and mode != "replace"):
        return None
    key = "straight" if mode == "straight" else "neural"
    return key if sizes.get(key) else None
