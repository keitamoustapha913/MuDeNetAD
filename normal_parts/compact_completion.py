"""Look for partial damage on the registered parts of a mobile inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .patch_break import align, fit, learn, patches, score, vote
from .texture_outline import TextureScan


def measurements(maps):
    return {
        "broad": score(maps),
        "fine": np.array([cv.blur(m, (5, 5)).max() for m in maps]),
    }


@dataclass
class CompactCompletion:
    types: object
    model: object
    template: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, types, seed):
        if types is None:
            return None

        def crops(images):
            points = [types.locate(types.search, types.center, im) for im in images]
            return patches(images, points)

        template, aligned = fit(crops(train))
        if not np.ptp(template):
            return None
        with torch.random.fork_rng(devices=[]):
            model = learn(aligned, seed)
        limits = {}
        for images in (aligned, align(crops(val), template)[0]):
            for name, values in measurements(vote(model, images)).items():
                limits[name] = max(limits.get(name, 0.0), float(values.max()))
        return cls(types, model, template, limits)

    def masks(self, image):
        points = self.types.locate(self.types.search, self.types.center, image)
        tiles, delta = align(patches([image], [points]), self.template)
        maps = vote(self.model, tiles)
        output = {}
        for name, values in measurements(maps).items():
            j = values.argmax()
            mask = np.zeros(image.shape[:2], bool)
            if values[j] > self.limits[name]:
                x, y = delta[j] + points[j, :2]
                mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
                mask = cv.warpAffine(maps[j], mat, image.shape[1::-1]) > 0.5
            output[name] = mask
        output["either"] = output["broad"] if output["broad"].any() else output["fine"]
        return output


@dataclass
class CompactScan:
    prior: TextureScan
    completion: CompactCompletion | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = TextureScan.learn(train, val, seed)
        scan = prior.prior.prior.scan
        completion = None
        if scan.route == "mobile":
            completion = CompactCompletion.learn(train, val, scan.base.types, seed)
        return cls(prior, completion)

    def masks(self, image):
        before = self.prior.predict(image)
        outputs = dict.fromkeys(("prior", "broad", "fine", "either"), before)
        if self.completion is not None and not before.any():
            outputs.update(self.completion.masks(image))
        return outputs

    def predict(self, image):
        return self.masks(image)["either"]
