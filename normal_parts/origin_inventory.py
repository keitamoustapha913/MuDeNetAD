"""Resolve regional material alarms using the inventory inside each learned region."""

from dataclasses import dataclass

import numpy as np

from .adaptive_origin import AdaptiveOrigin
from .area_landmarks import learn_landmarks
from .patch_origin import RegionInventory
from .region_substitution import RegionSubstitution
from .region_transfer import RegionTransfer
from .vacancy import Vacancy


@dataclass
class OriginInventory:
    origin: AdaptiveOrigin
    detector: object
    inventory: RegionInventory
    transfer: RegionTransfer | None
    substitution: RegionSubstitution | None

    @classmethod
    def learn(cls, train, val, seed):
        origin, evidence = AdaptiveOrigin.learn(train, val, seed)
        if origin is None:
            return None, evidence
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None:
            return None, evidence

        def collect(images):
            return np.stack([np.column_stack(detector.locate(im)) for im in images])

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": collect(train),
            "val": collect(val),
        }
        vacancy = Vacancy.learn(
            train, val, rows["train"], rows["val"], float(rows["radius"]), seed
        )
        if vacancy is None:
            return None, evidence
        inv = RegionInventory.learn(origin, train, val, rows, seed, vacancy)
        if inv is None:
            return None, evidence
        transfer = RegionTransfer.learn(origin, inv, train, val, seed)
        sub = RegionSubstitution.learn(origin, train, val, seed)
        evidence.update(
            expected=inv.net.expected.tolist(),
            limit=float(inv.net.limit),
            transfer=transfer is not None,
        )
        return cls(origin, detector, inv, transfer, sub), evidence

    def masks(self, image):
        row = np.column_stack(self.detector.locate(image))
        maps = self.origin.masks(image)
        blank = np.zeros(image.shape[:2], bool)
        base = maps.get("both", blank)
        event = self.inventory.predict(image, row)
        out = {"base": base}
        for name, ratio in (("open", 0.0), ("strict", 1.0), ("inventory", 0.5)):
            out[name] = base
            if event is not None and event[1] >= ratio * self.inventory.net.limit:
                out[name] = maps.get("local", blank) | event[0]
        inv = out["inventory"]
        out["consensus"] = (
            self.transfer.masks(image, inv, row, self.inventory)["consensus"]
            if self.transfer
            else inv
        )
        out["complete"] = out["consensus"]
        if not out["complete"].any() and self.substitution is not None:
            out["complete"] = self.substitution.masks(image)["supported"]
        return {k: m for k, m in out.items() if m.any()}

    def predict(self, image, previous):
        return self.masks(image).get("complete", previous)
