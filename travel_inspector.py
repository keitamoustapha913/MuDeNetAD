"""Optional compositional inspector with a silhouette-relative inventory review."""

from dataclasses import dataclass

from learned_composition import Inspector
from normal_parts.data import load_normals
from travel_edges import Edges
from travel_review import TravelReview
from travel_support import discover


def fit_review(root, seed):
    rows = discover(load_normals(root / "train/good"))
    if rows is None:
        return None
    return TravelReview.from_rows(rows, seed, Edges.learn(rows, seed), "near")


@dataclass
class TravelInspector:
    inspector: Inspector
    review: TravelReview | None

    @classmethod
    def fit(cls, scene, root, seed):
        return cls(Inspector.fit(scene, root, seed), fit_review(root, seed))

    def predict(self, image):
        prior = self.inspector.predict(image)
        return prior if self.review is None else self.review.predict(image, prior)
