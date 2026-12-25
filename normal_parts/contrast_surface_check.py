"""Measure masked surface changes learned through contrast perturbations."""

import numpy as np

from .contrast_surface import ContrastSurface
from .rim import segment
from .ring_color_check import audit, main


def compare(models, image):
    results = {
        name: np.zeros(image.shape[:2], bool)
        for name in ("scale", "noise", "both", "interior", "refined")
    }
    for model in models:
        for name, center, radius in model.proposals(image):
            area, mask = segment(image, center, radius)
            results[name] |= area
            if name == "interior":
                results["refined"] |= mask
    return results


def check(root, baseline, seed):
    return audit(root, baseline, seed, ContrastSurface, compare, "limits")


if __name__ == "__main__":
    main(check, __doc__)
