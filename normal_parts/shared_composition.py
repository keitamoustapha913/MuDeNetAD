"""Fit a logical localizer from normal image arrays alone."""

from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

from .area_landmarks import learn_landmarks
from .context_route import ContextRoute
from .dual_inventory import DualInventory
from .mass_count import MassCount
from .origin_inventory import OriginInventory

palette_mode = ContextVar("palette_mode", default=None)


def vacancy_mask(model, image):
    row = np.column_stack(model.detector.locate(image))
    vacancy = model.inventory.vacancy
    proposal = vacancy.predict(image, row)
    return vacancy.project(image.shape[:2], *proposal) if proposal is not None else None


@dataclass
class SharedComposition:
    route: str
    model: object
    detector: object = None

    @classmethod
    def learn(cls, train, val, seed):
        detector = learn_landmarks(train, seed, refine=True)
        if detector is not None:

            def collect(images):
                return np.stack([np.column_stack(detector.locate(im)) for im in images])

            rows = {
                "radius": getattr(detector, "radius", 3),
                "train": collect(train),
                "val": collect(val),
            }
            context, _ = ContextRoute.learn(train, val, rows, seed, refine_single=True)
            if context is not None:
                return cls("context", context, detector)
        origin, _ = OriginInventory.learn(train, val, seed)
        if origin is not None:
            return cls("material", origin)
        inventory = DualInventory.learn(train, val, seed, check_surplus=True)
        if inventory is not None:
            return cls("mobile", inventory)
        if detector is not None:
            mode = palette_mode.get()
            if mode is None:
                counts = MassCount.learn(
                    train, val, rows["train"], float(rows["radius"]), seed
                )
            else:
                from .role_palette import fit

                counts, _ = fit(
                    train,
                    val,
                    rows["train"],
                    rows["val"],
                    float(rows["radius"]),
                    seed,
                    hard=mode != "soft",
                    stable=mode == "stable",
                )
            if counts is not None:
                return cls("repeated", counts)
        raise ValueError("No supported composition model on these normal images")

    def predict(self, image):
        if self.route == "context":
            return self.model.predict(
                image, np.column_stack(self.detector.locate(image))
            )
        if self.route == "material":
            mask = self.model.predict(image, np.zeros(image.shape[:2], bool))
            if not mask.any():
                missing = vacancy_mask(self.model, image)
                if missing is not None:
                    return missing
            return mask
        if self.route == "mobile":
            return self.model.predict(image, lambda im: np.zeros(im.shape[:2], bool))
        if self.route == "repeated":
            return self.model.predict(image)
        raise ValueError("Unknown composition model")
