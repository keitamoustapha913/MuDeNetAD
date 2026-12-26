"""Learn where normal appearance groups differ, excluding movable parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .data import pose, translate
from .discovery import histogram


def support(centers, template):
    difference = centers.std(0).mean(2)
    level = cv.threshold(np.uint8(difference), 0, 255, cv.THRESH_OTSU)[0]
    return [(difference > level * f) & (template > 0.5) for f in (1.0, 0.5, 0.25)]


@dataclass
class Tint:
    template: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    recheck: object
    region: np.ndarray
    limits: dict
    faint: np.ndarray
    broad: np.ndarray
    floor: np.ndarray

    @classmethod
    def learn(cls, template, centers, scales, recheck, val):
        region, faint, broad = support(centers, template)
        if not region.any():
            return None
        model = cls(
            template,
            centers,
            scales,
            recheck,
            region,
            {},
            faint,
            broad,
            centers.max(3).min(0) * 0.5,
        )
        scores = np.array([model.measure(im)[0] for im in val])
        model.limits = {"max": scores.max(0).tolist(), "area": int(region.sum())}
        return model

    def measure(self, image):
        shift = pose(image, self.template)
        group = np.linalg.norm(
            self.recheck.prototypes - histogram(image), axis=1
        ).argmin()
        feature = translate(image, shift)
        delta = np.abs(feature - self.centers[group])
        z = cv.blur((delta / (self.scales[group] + 5)).mean(2), (7, 7))
        valid = np.ones(image.shape[:2], bool)
        floor = translate(self.floor, -np.array(shift))
        z = translate(z, -np.array(shift))
        for _, matrix, field, _ in self.recheck.measure(image):
            valid &= (
                cv.warpAffine(
                    np.ones(field.shape, np.uint8),
                    matrix,
                    image.shape[1::-1],
                    flags=cv.INTER_NEAREST,
                )
                == 0
            )
        region, faint, broad = [
            valid & (translate(m.astype("uint8"), -np.array(shift)) > 0)
            for m in (self.region, self.faint, self.broad)
        ]
        missing = int((region & (image.max(2) < floor)).sum())
        high = region & (z > 2)
        return (
            [int(high.sum()), float(np.sum(z[region].clip(0, 4))), missing],
            region,
            z,
            faint,
            broad,
        )

    def masks(self, image):
        values, region, z, faint, broad = self.measure(image)
        ratios = np.array(values) / np.maximum(1, self.limits["max"])
        output = {}
        if max(ratios[:2]) > 1:
            for name, mask in (
                ("full", region),
                ("weak", region & (z > 0.75)),
                ("strong", region & (z > 1.5)),
            ):
                output[name] = mask
                if min(ratios[:2]) > 2:
                    output["both_" + name] = mask
        if "both_full" in output and output["weak"].sum() > 0.75 * region.sum():
            output["unrestricted"] = region
            if ratios[2] <= 1:
                output.update(present=region, faint=faint, broad=broad)
        return output


@dataclass
class TintInspector:
    prior: object
    tint: Tint | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .imprint import ImprintInspector

        prior = ImprintInspector.learn(train, val, seed)
        if prior.recheck is None:
            return cls(prior, None)
        residual = prior.detector.prior.prior.residual
        tint = Tint.learn(
            residual.template, residual.centers, residual.scales, prior.recheck, val
        )
        return cls(prior, tint)

    def predict(self, image):
        if self.tint is not None:
            mask = self.tint.masks(image).get("faint")
            if mask is not None:
                return mask
        return self.prior.predict(image)
