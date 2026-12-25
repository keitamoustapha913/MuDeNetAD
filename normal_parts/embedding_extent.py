"""Look for patches contributing to the same anomalous neighborhood mean."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .agreement_calibration import levels
from .region_embedding import RegionEmbedding, encode, segment


def around(x, point):
    _, labels = cv.connectedComponents(np.uint8(x))
    return (labels == labels[point]) & x


def localize(image, x, field, point):
    y, u = point
    center = cv.blur(x, (19, 19))[point]
    evidence = x @ center / max(float(center @ center), 1e-8)
    width = 19
    active = np.zeros(field.shape, bool)
    active[max(0, y - width) : y + width + 1, max(0, u - width) : u + width + 1] = True
    result = {}
    for w in [1, 5, 11]:
        value = cv.blur(evidence, (w, w)) * active
        peak = np.unravel_index(value.argmax(), field.shape)
        for frac in [0.25, 0.5]:
            m = around(value > value[peak] * frac, peak)
            result[f"vote{w}_{frac}"] = (
                cv.resize(m.astype("f"), image.shape[1::-1]) > 0.5
            )
    for frac in (0.35, 0.5, 0.65):
        m = around(field > field[point] * frac, point)
        result[f"peak_{frac}"] = cv.resize(m.astype("f"), image.shape[1::-1]) > 0.5
    return result


@dataclass
class EmbeddingExtent:
    model: RegionEmbedding
    limits: dict

    @classmethod
    def learn(cls, origin, train, val, seed, mode, *, merge=False):
        model = RegionEmbedding.learn(origin, train, val, seed, mode, merge=merge)
        if model is None:
            return None

        def peaks(batch):
            return np.stack([model.peaks(im) for im in batch])

        return cls(model, levels(peaks(train), peaks(val)))

    def masks(self, image):
        z = encode(self.model.origin, image, self.model.mode)
        raw = [m.fields(z) for m in self.model.groups]
        fields = {
            key: np.maximum.reduce(
                [r / lim.clip(1e-6) for r, lim in zip(raw, limits, strict=True)]
            )
            for key, limits in self.limits.items()
        }
        out = {}
        for key in ("all", "tail"):
            scores = fields[key]
            for i, field in enumerate(scores.transpose(2, 0, 1)):
                if field.max() <= 1:
                    continue
                for frac in (0.55, 0.75):
                    out[f"{key}_{i}_{frac}"] = segment(field, image.shape[:2], frac)
        main = fields["held"][:, :, 4]
        if main.max() > 1:
            point = np.unravel_index(main.argmax(), main.shape)
            m = next(m for m in self.model.groups if m.sites[point])
            x = m.residuals(z)
            for key, mask in localize(image, x, main, point).items():
                for cutoff in ("held", "all", "tail"):
                    if fields[cutoff][point][4] > 1:
                        out[f"{cutoff}_{key}"] = mask
        return out


@dataclass
class MaterialNeighborhood:
    small: EmbeddingExtent
    broad: EmbeddingExtent

    @classmethod
    def learn(cls, origin, train, val, seed, *, merge=False):
        small = EmbeddingExtent.learn(origin, train, val, seed, "texture", merge=merge)
        if small is None:
            return None
        return cls(
            small, EmbeddingExtent.learn(origin, train, val, seed, "input", merge=merge)
        )

    def predict(self, image):
        small = self.small.masks(image).get("all_0_0.55")
        if small is not None and small.any():
            return small
        return self.broad.masks(image).get(
            "all_peak_0.35", np.zeros(image.shape[:2], bool)
        )


@dataclass
class NeighborhoodContext:
    prior: object
    neighborhood: MaterialNeighborhood | None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .region_substitution import SubstitutionContext

        prior = SubstitutionContext.learn(train, val, seed)
        if prior.substitution is None:
            return cls(prior, None)
        return cls(prior, MaterialNeighborhood.learn(prior.origin, train, val, seed))

    def predict(self, image):
        before = self.prior.predict(image)
        return (
            before
            if before.any() or self.neighborhood is None
            else self.neighborhood.predict(image)
        )
