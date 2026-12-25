"""Refit stripe predictors and audit each alarm on previously silent images."""

import cv2 as cv
import numpy as np

from .ring_color import refine
from .ring_color_check import audit, main
from .stripe_color import StripeSurface, fields


def compare(models, image):
    results = {
        key: np.zeros(image.shape[:2], "uint8")
        for key in ("peak", "average", "both", "expanded", "refined")
    }
    for surface in models:
        found = surface.inventory.components(image)
        if found is None:
            continue
        for row, kind in zip(*found, strict=True):
            model = surface.models.get(int(kind))
            if model is None:
                continue
            crop = surface.inventory.surface.crop(image, row, kind)
            raw = fields(model.model, crop)
            peak, average = raw > model.alarm
            masks = {"peak": peak, "average": average, "both": peak & average}
            if masks["both"].any():
                active = raw[1] > model.floor
                masks["expanded"] = refine(crop, active)
                masks["refined"] = refine(crop, active, expand=False)
            x, y, r = row
            for key, mask in masks.items():
                if mask.any():
                    scale = r / (mask.shape[0] / 2)
                    results[key] |= cv.warpAffine(
                        np.uint8(mask),
                        np.float32([[scale, 0, x - r], [0, scale, y - r]]),
                        image.shape[1::-1],
                        flags=cv.INTER_NEAREST,
                    )
    return results


def check(root, baseline, seed):
    return audit(root, baseline, seed, StripeSurface, compare, "samples")


if __name__ == "__main__":
    main(check, __doc__)
