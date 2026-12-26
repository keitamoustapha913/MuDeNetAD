"""Refine repeated parts with independent shape, thin-texture and bend evidence."""

from dataclasses import dataclass

import numpy as np

from .color_distance import SharedInspector
from .curved_trace import Curve
from .insert_outline import OutlineInspector
from .pivot_trace import Pivot
from .slender_insert import Slender


@dataclass
class TraceInspector:
    prior: OutlineInspector
    detector: object = None
    curve: Curve | None = None
    slender: Slender | None = None
    pivot: Pivot | None = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = OutlineInspector.learn(train, val, seed)
        profile = prior.prior.profile
        if prior.outline is None or profile is None:
            return cls(prior)
        shared = prior
        while not isinstance(shared, SharedInspector):
            shared = shared.prior
        return cls(
            prior,
            shared.detector,
            Curve(profile, profile.limits),
            cls.fit_slender(train, val, seed),
            Pivot.learn(train, val, seed),
        )

    limit_growth = False
    limit_extent = False
    fit_slender = staticmethod(Slender.learn)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.curve is None:
            return previous
        narrow = self.slender.masks(image)
        strong = narrow.get("3_2")
        broad = narrow.get("7_-2")
        area = self.prior.outline.shape.limits["area"]
        if (
            strong is not None
            and strong.sum() > area / 2
            and broad is not None
            and broad.sum() > previous.sum()
            and (not self.limit_extent or max(strong.sum(), broad.sum()) <= 2 * area)
            and (not self.limit_growth or broad.sum() <= 2 * strong.sum())
            and (strong & broad).sum() > strong.sum() / 2
        ):
            return broad
        bent = self.curve.masks(image).get("2_0.75_3")
        if bent is not None and bent.any():
            return bent
        if not previous.any():
            return previous
        # A global surface warning needs corroboration from the insert model.
        surface = self.detector.joint.surface.masks(image)["global"]
        if np.array_equal(surface, previous):
            extra = self.prior.outline.network.masks(image).get("11_0")
            if extra is None or not (extra & previous).any():
                return np.zeros_like(previous)
        if self.detector.axial is not None and self.pivot is not None:
            original = self.detector.axial.masks(image).get("core_1.0")
            if original is not None and np.array_equal(previous, original):
                checks = self.curve.profile.masks(image)
                if not any(
                    k in checks for k in ("prefix_all_2", "confident_all_2")
                ) and "wide_1.0" not in self.pivot.masks(image):
                    return np.zeros_like(previous)
        return previous


class SupportedTraceInspector(TraceInspector):
    """Require at least half the proposed area in high-confidence evidence by size."""

    limit_growth = True


class LocalTraceInspector(SupportedTraceInspector):
    """Reject single-insert proposals larger than two typical learned components."""

    limit_extent = True
