"""Recheck location-dependent warnings against healthy patches from all positions."""

import cv2 as cv
import numpy as np
import torch

from .shared_local_flow import LocalFlow, features, fit, supported


class Portable:
    @classmethod
    def learn(cls, train, valid, seed, local=None):
        self = cls()
        bank = np.stack([features(im) for im in train[::3]])
        held = [features(im) for im in valid]
        self.local = local if local is not None else LocalFlow(bank, held, seed)
        self.net, self.mean, self.sd = fit(bank, seed, steps=900)
        self.limit = (
            np.stack([self.maps(z).max((1, 2)) for z in held]).max(0).clip(0.01)
        )
        return self

    @torch.no_grad()
    def maps(self, z):
        x = (
            self.net((torch.from_numpy(z.reshape(-1, 18)) - self.mean) / self.sd)
            .numpy()
            .reshape(z.shape[:2])
        )
        return np.stack([x, cv.blur(x, (3, 3)), cv.blur(x, (5, 5))])

    def options(self, image):
        z = features(image)
        opts = dict(self.local.options(z, image.shape[:2]))
        if not supported({k: m.sum() for k, m in opts.items()}):
            return
        mask = opts["05"]
        grid = (
            cv.resize(mask.astype("B"), z.shape[1::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )
        if not grid.any():
            return
        scores = self.maps(z)[:, grid].max(1) / self.limit
        for key, response in zip(("raw", "medium", "wide"), scores, strict=True):
            yield key, (max(0.0, float(response)), mask)


def reject(area, options, method="selected"):
    if not area or "raw" not in options or area != options["raw"][1]:
        return False
    if method == "all":
        return True
    scores = [options[k][0] for k in ("raw", "medium", "wide")]
    if method == "selected":
        return np.median(scores) < 0.8
    if method == "strict":
        return np.median(scores) < 1
    return options[method][0] < 0.8


class PortableReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from moving_damage import DamageReview

        from .shared_fray import FrayReview

        prior = FrayReview.learn(train, valid, seed)
        if prior.model is None:
            return cls(prior, None)
        stage = prior
        while stage is not None and not isinstance(stage, DamageReview):
            stage = getattr(stage, "prior", None)
        local = stage.base.flow if stage is not None else None
        return cls(prior, Portable.learn(train, valid, seed, local))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        options = dict(self.model.options(image))
        if reject(
            prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()}
        ) and np.array_equal(options["raw"][1], prior):
            return np.zeros_like(prior)
        return prior
