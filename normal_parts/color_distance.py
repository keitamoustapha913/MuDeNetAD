"""Estimate distance to frequently observed normal colors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def indices(image):
    b, g, r = cv.split(image)
    return (np.int32(b >> 2) * 64 + (g >> 2)) * 64 + (r >> 2)


@dataclass
class ColorDistance:
    table: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        count = np.zeros(64**3, np.int64)
        for im in train:
            count += np.bincount(indices(im).ravel(), minlength=count.size)
        threshold = max(1, len(train) // 8)
        if count.max() < threshold:
            return None
        distance = distance_transform_edt(count.reshape(64, 64, 64) < threshold)
        model = cls(distance.astype("f").ravel(), {})
        scores = np.stack([model.peaks(im) for im in val])
        model.limits = {
            str(q): np.quantile(scores, q, axis=0).tolist() for q in (0.9, 0.98, 1.0)
        }
        return model

    def fields(self, image):
        d = self.table[indices(image)]
        return [cv.blur(d, (n, n)) for n in (3, 7, 15)]

    def peaks(self, image):
        return [float(f.max()) for f in self.fields(image)]

    def masks(self, image):
        fields = self.fields(image)
        out = {}
        for q, limits in self.limits.items():
            selected = np.zeros(image.shape[:2], bool)
            for f, t in zip(fields, limits, strict=True):
                peaks = f > t
                if peaks.any():
                    _, labels = cv.connectedComponents(np.uint8(f > t * 0.5))
                    selected |= np.isin(labels, np.unique(labels[peaks]))
            out[q] = selected
        return out


class ColorCore(ColorDistance):
    """Keep local color evidence around a validated peak without its blur halo."""

    def masks(self, image):
        proposal = super().masks(image)["1.0"]
        d = self.table[indices(image)]
        ref = self.limits["1.0"][0]
        return {
            key: proposal & (d > factor * ref)
            for key, factor in (("quarter", 0.25), ("half", 0.5), ("full", 1.0))
        }


@dataclass
class RepeatedInspector:
    """Combine count, geometry, surface and color evidence on repeated inventories."""

    joint: object
    surplus: object
    axial: object
    erasure: object
    color: ColorCore

    @classmethod
    def from_joint(cls, joint, train, val, seed):
        from .axial_detail import AxialDetail
        from .partial_erasure import Underweight
        from .recolored_parts import VisibleSurplus

        if joint.composition.route != "repeated":
            raise ValueError("Requires a repeated inventory")
        counts = joint.composition.model
        surplus = VisibleSurplus.learn(counts, train, val, seed)
        axial = AxialDetail.learn(train, val, counts.mass.table, seed)
        erasure = Underweight.learn(train, val, counts.mass, seed)
        return cls(joint, surplus, axial, erasure, ColorCore.learn(train, val))

    def primary(self, image):
        warning = self.joint.composition.predict(image)
        if warning.any():
            return self.surplus.predict(image, warning) if self.surplus else warning
        if self.axial:
            proposal = self.axial.masks(image).get("core_1.0")
            if proposal is not None and proposal.any():
                return proposal
        surface = self.joint.surface.masks(image)["global"]
        if surface.any():
            return surface
        if self.erasure:
            proposal = self.erasure.masks(image).get("positive")
            if proposal is not None and proposal.any():
                return proposal
        return warning

    def predict(self, image):
        warning = self.primary(image)
        if warning.any() or self.color is None:
            return warning
        return self.color.masks(image)["quarter"]


@dataclass
class SharedInspector:
    """Select the detector from normal views and fit its component checks once."""

    route: str
    detector: object

    @classmethod
    def learn(cls, train, val, seed):
        from .stable_detail import DetailFallback
        from .surface_envelope import JointComposition

        joint = JointComposition.learn(train, val, seed)
        route = joint.composition.route
        detector = (
            RepeatedInspector.from_joint(joint, train, val, seed)
            if route == "repeated"
            else DetailFallback.learn(train, val, seed, joint=joint)
        )
        return cls(route, detector)

    def predict(self, image):
        return self.detector.predict(image)
