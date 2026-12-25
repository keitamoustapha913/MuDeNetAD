"""Measure changes in the local concentration of learned appearance classes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .mixture import Mixture, colors


@torch.no_grad()
def concentration(model, image):
    x = torch.from_numpy(colors(image)[model.mask])
    prob = model.net((x - model.mean) / model.scale).softmax(-1).numpy()
    field = np.zeros((*model.mask.shape, prob.shape[1]), "f")
    field[model.mask] = prob
    density = cv.blur(field, (9, 9))
    return density, density[model.mask].max(0)


def extent(model, density, j):
    # Grow a contiguous area around the densest point of the excess class.
    x = density[:, :, j] * model.mask
    peak = np.unravel_index(x.argmax(), x.shape)
    _, labels = cv.connectedComponents(np.uint8(x > x[peak] * 0.5))
    return (labels == labels[peak]) & model.mask


@dataclass
class RegionSubstitution:
    labels: np.ndarray
    regions: dict

    @classmethod
    def learn(cls, origin, train, val, seed):
        if not origin.active:
            return None
        regions = {}
        for j in np.flatnonzero(origin.variable):
            model = Mixture.learn(train, val, origin.labels == j, seed)
            if model is None:
                continue
            rows = np.stack(
                [model.measure(im) for split in (train, val) for im in split]
            )
            peaks = np.stack(
                [concentration(model, im)[1] for split in (train, val) for im in split]
            )
            regions[int(j)] = (model, rows.min(0), np.median(rows, 0), peaks.max(0))
        return cls(origin.labels, regions)

    def masks(self, image):
        result = {
            k: np.zeros_like(self.labels, bool)
            for k in (
                "shared",
                "individual",
                "ratio",
                "combined",
                "excess",
                "shortage",
                "peak",
                "local",
                "selective",
                "supported",
            )
        }
        for model, low, center, peak in self.regions.values():
            v = model.measure(image)
            excess = (v > model.balance.ceiling).any()
            shortage = (v < low).any()
            alarms = {
                "shared": model.balance.substitution(v),
                "individual": shortage and excess,
                "ratio": excess and (v < center * 0.5).any(),
                "combined": shortage and excess and (v < center * 0.5).any(),
                "excess": excess,
                "shortage": shortage,
            }
            if excess:
                density, high = concentration(model, image)
                j = np.argmax(v / model.balance.ceiling.clip(1e-8))
                local = extent(model, density, j)
                concentrated = high[j] > peak[j]
                if concentrated:
                    result["peak"] |= local
                if shortage:
                    result["local"] |= local
                    result["selective"] |= local if concentrated else model.mask
                    if not concentrated:
                        result["supported"] |= model.mask
            for name, flag in alarms.items():
                if flag:
                    result[name] |= model.mask
        return {
            k: cv.resize(v.astype("f"), image.shape[1::-1]) > 0.5
            for k, v in result.items()
        }


@dataclass
class SubstitutionContext:
    """Only add a distributed substitution when all prior checks abstain."""

    prior: object
    substitution: RegionSubstitution | None
    origin: object | None = None

    @classmethod
    def learn(cls, train, val, seed=42, *, region_attempts=3):
        from .partition_context import PartitionContext
        from .patch_origin import PatchOrigin

        prior = PartitionContext.learn(train, val, seed)
        origin = PatchOrigin.learn(train, val, seed, region_attempts=region_attempts)
        return cls(prior, RegionSubstitution.learn(origin, train, val, seed), origin)

    def predict(self, image):
        result = self.prior.predict(image)
        if result.any() or self.substitution is None:
            return result
        return self.substitution.masks(image)["supported"]
