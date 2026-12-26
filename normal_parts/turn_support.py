"""Find pairs of unexplained details related by a half turn in the same image."""

import cv2 as cv
import numpy as np

from .half_turn import evidence
from .texture_residual import hull
from .withheld_object import regions


def symmetry(z):
    h, w = z.shape
    shape = (cv.getOptimalDFTSize(2 * h - 1), cv.getOptimalDFTSize(2 * w - 1))
    spectrum = np.fft.rfft2(z, s=shape, axes=(0, 1))
    scores = np.fft.irfft2(spectrum * spectrum, s=shape, axes=(0, 1))[
        : 2 * h - 1, : 2 * w - 1
    ]
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    out = np.zeros_like(z)
    sl = np.s_[max(0, y - h + 1) : min(h, y + 1), max(0, x - w + 1) : min(w, x + 1)]
    out[sl] = z[sl] * z[sl][::-1, ::-1]
    return out


def proposal(product, width):
    bridge = cv.dilate(
        np.uint8(product > 0),
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width)),
    )
    _, labels = cv.connectedComponents(bridge)
    mass = np.bincount(labels.ravel(), weights=product.ravel())
    mass[0] = 0
    i = mass.argmax()
    mask = (product > 0) & (labels == i)
    return float(mass[i]), hull(mask) if mask.any() else mask


class TurnSupport:
    @classmethod
    def learn(cls, inventory, train, val, area):
        self = cls()
        self.inventory = inventory
        self.area = area
        data = np.concatenate([evidence(im)[area][::30] for im in train])
        self.cutoffs = np.quantile(data, [0.90, 0.95])
        self.limits = {}
        for im in val:
            for name, (mass, _) in self.responses(im).items():
                self.limits[name] = max(mass, self.limits.get(name, 0))
        return self

    def responses(self, im):
        covered = np.uint8(regions(self.inventory, im) > 0)
        field = evidence(im)
        out = {}
        for margin in (9, 17):
            area = self.area & (
                cv.dilate(covered, np.ones((margin, margin), np.uint8)) == 0
            )
            for i, t in enumerate(self.cutoffs):
                z = np.where(area, np.maximum(field - t, 0), 0).astype("f")
                product = symmetry(z)
                for width in (11, 31):
                    out[f"{margin}_{i}_{width}"] = proposal(product, width)
        return out


def pair_limit(train):
    from .prompt_outline import foreground_regions

    sizes = [area for *_, area in foreground_regions(train)]
    return int(2 * np.median(sizes)) if sizes else 0


def eligible(before, proposed, intersection, limit):
    return intersection > 0 and max(before, proposed) <= limit


class TurnInspector:
    def __init__(self, prior, model, limit):
        self.prior = prior
        self.route = prior.route
        self.model = model
        self.limit = limit

    @classmethod
    def learn(cls, train, val, seed):
        from .dim_repetition import moving
        from .patch_mass import RegionalRescue
        from .spatial_tip import find_stage
        from .texture_inspector import TextureInspector

        prior = RegionalRescue.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior, None, 0)
        stage = find_stage(prior, TextureInspector)
        motion = moving(train)
        if stage is None or stage.texture is None or motion is None:
            return cls(prior, None, 0)
        model = TurnSupport.learn(stage.texture.inventory, train, val, motion[1])
        return cls(prior, model, pair_limit(train))

    def predict(self, image):
        prior = self.prior.predict(image)
        size = prior.sum()
        if self.model is None or not 0 < size <= self.limit:
            return prior
        name = "9_0_31"
        mass, mask = self.model.responses(image)[name]
        if mass > self.model.limits[name] and eligible(
            size, mask.sum(), (mask & prior).sum(), self.limit
        ):
            return mask | prior
        return prior
