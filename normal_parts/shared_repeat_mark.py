"""Use an accepted mark to look for related damage on the same item."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import companion
from . import shared_spot as previous
from .hollow_extent import extent, train_extent
from .local_hollow import minima
from .rim import segment
from .shared_experts import groups


def item_bank(images, parts):
    return [
        cv.resize(im[y : y + w, x : x + w], (128, 128), interpolation=cv.INTER_AREA)
        for im in images
        for _, crops in groups(im, parts)
        for x, y, w, _ in crops
    ]


def preserve(original, learned):
    return learned if original.any() and not (original & ~learned).any() else original


def neighbors(image, point, size):
    points = minima(image)
    distance = np.linalg.norm(points - point, axis=1)
    return points[(distance > size) & (distance <= 3 * size)]


def strongest(descriptors, accepted):
    if not accepted.any():
        return None
    contrast = np.linalg.norm(descriptors[:, -3:], axis=1)
    return int(np.where(accepted, contrast, -np.inf).argmax())


@dataclass
class Repeat:
    spot: previous.Spot
    outline: object
    models: dict

    @classmethod
    def learn(cls, spot, images, seed, *, controls=False):
        if spot is None:
            return None
        crops = item_bank(images, spot.parts)
        if not crops:
            return None
        bank = np.stack(crops)
        data = companion.pairs(bank, seed, 5500)
        if len(np.unique(data[2])) != 2:
            return None
        outline = train_extent(bank, seed)
        if outline is None:
            return None
        modes = ("solo", "paired") if controls else ("paired",)
        return cls(
            spot, outline, {mode: companion.fit(data, seed, mode) for mode in modes}
        )

    def options(self, image, prior):
        out = dict.fromkeys(
            ("prior", "replace", "preserve", "contrast", "solo", "joint"), prior
        )
        if prior.any():
            return out
        selection = self.spot.proposals(image).get("joint")
        if selection is None:
            return out
        center, size = selection
        point = center[::-1]
        old = segment(image, center, size)[1]
        out["prior"] = old
        learned = extent(self.outline, image, point)
        out["replace"] = learned
        base = preserve(old, learned)
        for key in ("preserve", "contrast", "solo", "joint"):
            out[key] = base
        if not old.any():
            return out
        points = neighbors(image, point, size)
        if not len(points):
            return out
        samples = companion.describe(
            np.stack([companion.sample(image, q) for q in [point, *points]])
        )
        anchor = np.repeat(samples[:1], len(points), axis=0)
        tests = {"contrast": np.ones(len(points), bool)}
        for mode, model in self.models.items():
            tests["joint" if mode == "paired" else mode] = (
                companion.score(model, anchor, samples[1:], mode) > 0
            )
        for key, accepted in tests.items():
            index = strongest(samples[1:], accepted)
            if index is None:
                continue
            q = points[index]
            extra = extent(self.outline, image, q) & segment(image, q[::-1], size)[1]
            out[key] = base | extra
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    repeat: Repeat | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Repeat.learn(base.spot, images, seed))

    def predict(self, image):
        if self.repeat is None:
            return self.base.predict(image)
        return self.repeat.options(image, self.base.base.predict(image))["joint"]
