"""Model normal patch appearance conditioned on the local healthy distribution."""

import cv2 as cv
import numpy as np
import torch

from .material_patch import features
from .site_item_density import fit


def context(bank):
    center = bank.mean(0)
    spread = bank.std(0)
    x = np.concatenate((center, np.log1p(spread)), axis=-1).reshape(-1, 36)
    return torch.from_numpy((x - x.mean(0)) / x.std(0).clip(min=0.01))


def outline(field, shape, fraction):
    _, labels = cv.connectedComponents((field > fraction * field.max()).astype("B"))
    support = labels == labels.flat[field.argmax()]
    return (
        cv.resize(support.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


class LocalFlow:
    def __init__(self, bank, held, seed):
        self.condition = context(bank)
        self.model, self.mean, self.sd = fit(
            bank, seed, steps=900, context=self.condition
        )
        refs = np.stack([self.response(v) for v in bank[::4]])
        self.center = np.median(refs, axis=0)
        self.scale = np.median(abs(refs - self.center), axis=0)
        self.scale += np.median(self.scale) + 0.01
        self.limit = np.max([self.maps(v).max(axis=(1, 2)) for v in held], 0)

    @torch.no_grad()
    def response(self, v):
        x = (torch.from_numpy(v.reshape(-1, 18)) - self.mean) / self.sd
        return self.model(x, self.condition).numpy().reshape(v.shape[:2])

    def maps(self, v):
        raw = self.response(v)
        excess = (raw - self.center) / self.scale
        return np.stack((cv.blur(raw, (3, 3)), cv.blur(excess, (3, 3)), excess))

    def options(self, v, shape):
        for i, field in enumerate(self.maps(v)):
            if field.max() > max(self.limit[i], 0):
                for f in (2, 5, 8):
                    yield str(i) + str(f), outline(field, shape, f / 10)

    @classmethod
    def learn(cls, train, valid, seed):
        return cls(
            np.stack([features(im) for im in train[::3]]),
            [features(im) for im in valid],
            seed,
        )


def supported(areas):
    """Require both alarms and a broad footprint at the 640-pixel input scale."""
    return "22" in areas and areas.get("02", 0) >= 1000


class FlowReview:
    """Optional second pass on empty inspector masks at a 640-pixel long edge."""

    def __init__(self, inspector, flow):
        self.inspector = inspector
        self.flow = flow

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_live import Inspector

        if max(train.shape[1:3]) != 640:
            raise ValueError("Expected a 640-pixel long edge")
        return cls(
            Inspector.learn(train, valid, seed), LocalFlow.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.inspector.predict(image)
        if prior.any():
            return prior
        options = dict(self.flow.options(features(image), prior.shape))
        if supported({k: v.sum() for k, v in options.items()}):
            return options["05"]
        return prior
