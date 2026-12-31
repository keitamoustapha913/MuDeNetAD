"""Combine partial identity conflicts and broad missing-inventory reviews."""

from dataclasses import dataclass

import numpy as np

from learned_composition import Inspector
from normal_parts.area_landmarks import thumbnail
from normal_parts.data import load_normals
from role_territory import Territory
from travel_forecast import Forecast
from travel_review import TravelReview
from travel_support import discover


@dataclass
class InventoryReview:
    roles: Territory | None
    travel: TravelReview | None

    @classmethod
    def fit(cls, root, seed):
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        roles = Territory.fit(
            np.stack([thumbnail(x) for x in train]),
            np.stack([thumbnail(x) for x in valid]),
            seed,
        )
        rows = discover(train)
        travel = (
            None
            if rows is None
            else TravelReview.from_rows(
                rows, seed, Forecast.learn(rows, seed), "reachable"
            )
        )
        return cls(roles, travel)

    def predict(self, image, prior):
        if not prior.any():
            return prior
        if self.roles is not None:
            options = self.roles.candidates(image)
            if options and np.array_equal(options["original"], prior):
                return options["network"]
        return self.travel.predict(image, prior) if self.travel is not None else prior


@dataclass
class InventoryInspector:
    inspector: Inspector
    review: InventoryReview

    @classmethod
    def fit(cls, scene, root, seed):
        return cls(Inspector.fit(scene, root, seed), InventoryReview.fit(root, seed))

    def predict(self, image):
        return self.review.predict(image, self.inspector.predict(image))
