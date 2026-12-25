"""Audit color changes across concentric circles on previously silent images."""

import numpy as np

from .rim import RimSurface
from .ring_color_check import audit, main


def compare(models, image):
    results = {
        name: np.zeros(image.shape[:2], bool)
        for name in ("raw", "relative", "refined", "joint", "final")
    }
    for model in models:
        for name, (area, mask) in model.proposals(image):
            results[name] |= area
            if name == "relative":
                results["refined"] |= mask
            elif name == "joint":
                results["final"] |= mask
    return results


def check(root, baseline, seed):
    return audit(root, baseline, seed, RimSurface, compare, "limits")


if __name__ == "__main__":
    main(check, __doc__)
