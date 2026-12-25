"""Refit surface controls using the same discovered components and normal limits."""

from dataclasses import dataclass

import numpy as np

from localization_metrics import load_mask

from .contrast_repeat import InventoryOnly
from .contrast_surface import ContrastNet, ContrastSurface
from .data import load_normals, read
from .ring_color_check import discover, main


class Untrained(ContrastSurface):
    @staticmethod
    def fit_models(values, seed):
        # The two detectors share their initial weights. Calibration still
        # estimates normal maxima and uses the training feature covariance.
        return [
            ContrastNet.fit(values, seed, mode, steps=0) for mode in ("scale", "noise")
        ]


@dataclass
class Differences:
    model: ContrastNet

    def score(self, values):
        return self.model.score(values[..., -3:])


class NoContext(ContrastSurface):
    @staticmethod
    def fit_models(values, seed):
        return [
            Differences(ContrastNet.fit(values[:, -3:], seed, mode))
            for mode in ("scale", "noise")
        ]


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    inventories = list(discover(train, validation, seed, surface=InventoryOnly))
    if not inventories:
        raise ValueError("No component inventory")
    counts = {}
    for name, cls in (("untrained", Untrained), ("difference_only", NoContext)):
        models = [cls.learn(inv, train, validation, seed) for inv in inventories]
        counts[name] = {}
        for key, (_, predicted, foreground) in baseline["counts"].items():
            if predicted:
                continue
            path = root / "test" / (key + ".png")
            image = read(path)
            mask = np.zeros(image.shape[:2], bool)
            for model in models:
                region = model.predict(image)
                if region is not None:
                    mask |= region
            if mask.any():
                hits = (
                    int(
                        (
                            mask & load_mask(root, path.parent.name, path, mask.shape)
                        ).sum()
                    )
                    if foreground
                    else 0
                )
                counts[name][key] = [hits, int(mask.sum()), foreground]
    return counts


if __name__ == "__main__":
    main(check, __doc__)
