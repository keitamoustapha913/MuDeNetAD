"""Fit one composition inspector using only healthy arrays and a seed."""

from dataclasses import dataclass

import numpy as np

from moving_roles import MobileRoles

from .shared_blend import ReviewedBlend
from .shared_dividers import ArrayInspector
from .shared_origin import Review
from .shared_presence import Mixture
from .shared_span import Span
from .site_motion_inventory import MotionInventory


@dataclass
class Inspector:
    route: str
    model: object
    shape: tuple

    @classmethod
    def learn(cls, train, valid, seed, *, review_material=True, blend_material=True):
        if (
            train.shape[1:] != valid.shape[1:]
            or train.ndim != 4
            or train.shape[-1] != 3
            or train.dtype != np.uint8
            or valid.dtype != np.uint8
        ):
            raise ValueError("Expected matching batches of BGR images")
        material = ReviewedBlend if blend_material else Review
        for route, model in (
            ("array", ArrayInspector),
            ("mixture", material if review_material else Mixture),
            ("span", Span),
            ("mobile", MobileRoles),
        ):
            fitted = model.learn(train, valid, seed)
            if fitted is not None:
                return cls(route, fitted, train.shape[1:])
        fitted = MotionInventory.learn(
            train,
            valid,
            seed,
            foreground=True,
            motion_interior=True,
            motion_context=True,
            motion_frame=True,
        )
        if fitted is None:
            raise ValueError("No stable composition discovered")
        return cls("motion", fitted, train.shape[1:])

    def predict(self, image):
        if image.shape != self.shape or image.dtype != np.uint8:
            raise ValueError("Expected an image matching the training batch")
        result = self.model.predict(image)
        mask = result[0] if self.route == "span" else result
        if mask.shape != image.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("Expected a boolean pixel mask")
        return mask
