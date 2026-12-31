"""Compose the learned inspection pipeline with mobile inventory occupancy."""

from dataclasses import dataclass

from learned_composition import Inspector
from vacant_area import Vacancy
from vacant_area_live import fit_review


@dataclass
class VacancyInspector:
    inspector: Inspector
    review: Vacancy | None

    @classmethod
    def fit(cls, scene, root, seed):
        return cls(Inspector.fit(scene, root, seed), fit_review(root, seed))

    def predict(self, image):
        prior = self.inspector.predict(image)
        return prior if self.review is None else self.review.predict(image, prior)
