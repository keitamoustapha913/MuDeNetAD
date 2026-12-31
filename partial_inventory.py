"""Review missing positions, conflicting identities and freely moving inventories."""

from dataclasses import dataclass

import numpy as np

from forecast_inspector import fit_review
from learned_composition import Inspector
from normal_parts.area_landmarks import thumbnail
from normal_parts.data import read
from role_shortage import Shortage
from travel_review import TravelReview


@dataclass
class PartialReview:
    shortage: Shortage | None
    travel: TravelReview | None

    @classmethod
    def fit(cls, root, seed):
        def load(split):
            return np.stack(
                [
                    thumbnail(read(p))
                    for p in sorted((root / split / "good").glob("*.png"))
                ]
            )

        model = Shortage.fit(load("train"), load("validation"), seed)
        return cls(model, None if model is not None else fit_review(root, seed))

    def predict(self, image, prior):
        if not prior.any():
            return prior
        if self.shortage is None:
            return (
                self.travel.predict(image, prior) if self.travel is not None else prior
            )
        options = self.shortage.options(image, int(prior.sum()))
        if options:
            return options["observed"]
        return self.shortage.roles.predict(image, prior)


@dataclass
class PartialInspector:
    inspector: Inspector
    review: PartialReview

    def predict(self, image):
        return self.review.predict(image, self.inspector.predict(image))

    @classmethod
    def fit(cls, scene, root, seed):
        return cls(Inspector.fit(scene, root, seed), PartialReview.fit(root, seed))
