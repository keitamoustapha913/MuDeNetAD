"""Refine linked observations with a foreground learned from normal landmarks."""

from dataclasses import dataclass

import numpy as np

from .area_landmarks import thumbnail
from .landmark_surface import LandmarkSurface
from .variant_scan import VariantScan


@dataclass
class SurfaceScan:
    prior: VariantScan
    surface: LandmarkSurface | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = VariantScan.learn(train, val, seed)
        scan = prior.scan
        if scan.route != "linked":
            return cls(prior, None)
        detector = scan.detector
        rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
        radius = (
            detector.radius
            * max(train[0].shape[:2])
            / max(thumbnail(train[0]).shape[:2])
        )
        return cls(prior, LandmarkSurface.learn(train, val, rows, radius, seed))

    def masks(self, image):
        prior = self.prior.predict(image)
        if self.surface is None:
            return {"prior": prior, "local": prior}
        return self.surface.masks(image, prior)

    def predict(self, image):
        return self.masks(image)["local"]
