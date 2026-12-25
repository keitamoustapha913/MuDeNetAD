"""Combine independently learned mobile populations using normal validation data."""

from dataclasses import dataclass

import numpy as np

from .area_landmarks import learn_landmarks
from .axis_balance import AxisBalance
from .landmark_inventory import LandmarkInventory
from .rank_surplus import RankSurplus
from .set_balance import BalancedParts


def supported(validation):
    own = validation["normal"]
    return own["spread"] < min(own["shuffled_spread"], validation["shuffle"]["spread"])


@dataclass
class DualInventory:
    compact: BalancedParts
    detector: object = None
    minimum: float | None = None
    axis: AxisBalance | None = None
    surplus: RankSurplus | None = None

    @classmethod
    def learn(cls, train, val, seed, *, check_surplus=False):
        compact = BalancedParts.learn(train, val, seed)
        if compact is None or not supported(compact.validation):
            return None
        result = cls(compact)
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None or detector.count < 2:
            return result
        inventory = LandmarkInventory.learn(detector, val)
        if inventory is None or inventory.fixed:
            return result

        def collect(images):
            return np.stack([np.column_stack(detector.locate(im)) for im in images])

        checks = collect(val)
        minimum = checks[:, -2, 2].min()
        if not np.isfinite(minimum):
            return result
        result.detector = detector
        result.minimum = float(minimum)
        if detector.count == 2:
            rows = {
                "radius": getattr(detector, "radius", 3),
                "train": collect(train),
                "val": checks,
            }
            result.axis = AxisBalance.learn(train, val, rows, seed)
            if check_surplus and result.axis is not None:
                result.surplus = RankSurplus.learn(result.axis, train, val, rows, seed)
        return result

    def masks(self, image):
        compact, _ = self.compact.inspect(image)
        masks = {k: compact[k] for k in ("count", "shuffle", "normal", "restore")}
        if self.detector is not None:
            row = np.column_stack(self.detector.locate(image))
            if row[-2, 2] < self.minimum:
                masks["short"] = self.compact.space.predict(image)
            if self.axis is not None:
                if (
                    self.surplus is not None
                    and not masks["restore"].any()
                    and "short" not in masks
                ):
                    options, _ = self.surplus.inspect(image, row)
                    if "combined" in options:
                        masks["surplus"] = options["combined"]
                masks["axis"] = self.axis.masks(image, row)["ranked"]
        return masks

    def predict(self, image, previous):
        """Use the earlier detector when no paired model or mobile alarm applies."""
        masks = {k: v for k, v in self.masks(image).items() if v.any()}
        name = select(masks, self.axis is not None)
        if name == "prior":
            return previous(image)
        return masks.get(name, np.zeros(image.shape[:2], bool))


def select(active, paired, mode="joint"):
    """Prioritize a compact inventory repair, then a shortage, then pair extent."""
    if mode == "prior":
        return "prior"
    compact = mode if mode in ("count", "shuffle", "normal") else "restore"
    if compact in active:
        return compact
    if mode in ("shortage", "joint") and "short" in active:
        return "short"
    if paired and mode == "joint" and "surplus" in active:
        return "surplus"
    if paired and mode in ("pair", "joint"):
        return "axis"
    return "prior"
