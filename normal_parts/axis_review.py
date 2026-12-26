"""Reconcile ambiguous paired extents with independent component warnings."""

from dataclasses import dataclass

import numpy as np

from .fragment_inspector import FragmentInspector
from .paired_extent import lengths
from .protected_growth import ProtectedGrowth
from .spatial_tip import find_stage
from .texture_inspector import TextureInspector


def decision(sizes, expected, tolerance, ranked_area, adjusted_area):
    if max(sizes) > max(expected) + tolerance:
        return "fragment"
    if (
        max(abs(s - min(expected)) for s in sizes) <= tolerance
        and 0 < adjusted_area < ranked_area
    ):
        return "adjusted"
    return "keep"


@dataclass
class AxisReview:
    prior: ProtectedGrowth
    inventory: object
    fragments: object

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = ProtectedGrowth.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior, None, None)
        texture = find_stage(prior, TextureInspector)
        stage = find_stage(prior, FragmentInspector)
        inventory = texture.texture.inventory if texture and texture.texture else None
        return cls(prior, inventory, stage.fragments if stage else None)

    def predict(self, image):
        old = self.prior.predict(image)
        if self.inventory is None or not old.any():
            return old
        axis = self.inventory.axis
        row = np.column_stack(self.inventory.detector.locate(image))
        masks = axis.masks(image, row)
        ranked = masks["ranked"]
        if 3 * (old & ranked).sum() < old.sum() + ranked.sum():
            return old
        views, _ = axis.rank.observe(image, row, axis.pose.radius, axis.bounds[0])
        sizes = lengths(axis.endpoint, views[None])[0]
        action = decision(
            sizes, axis.expected, axis.tolerance, ranked.sum(), masks["adjusted"].sum()
        )
        if action == "fragment" and self.fragments is not None:
            return self.fragments.masks(image).get("train_peak_1", old)
        return masks["adjusted"] if action == "adjusted" else old
