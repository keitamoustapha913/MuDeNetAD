"""Replace the inventory edge radius with forecasts learned from normal views."""

from learned_composition import Inspector
from normal_parts.data import load_normals
from travel_forecast import Forecast
from travel_inspector import TravelInspector
from travel_review import TravelReview
from travel_support import discover


def fit_review(root, seed):
    rows = discover(load_normals(root / "train/good"))
    if rows is None:
        return None
    return TravelReview.from_rows(rows, seed, Forecast.learn(rows, seed), "reachable")


class ForecastInspector(TravelInspector):
    @classmethod
    def fit(cls, scene, root, seed):
        return cls(Inspector.fit(scene, root, seed), fit_review(root, seed))
