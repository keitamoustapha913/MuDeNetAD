"""Verify the forecast reviewer against real integrated masks and alternative boundaries."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import load_normals
from travel_calibration import Calibrated
from travel_edges import Edges
from travel_review import TravelReview
from travel_support import discover
from vacant_area_live import verify


@dataclass
class Comparison:
    review: TravelReview
    edges: Edges

    @classmethod
    def fit(cls, root, seed):
        rows = discover(load_normals(root / "train/good"))
        if rows is None:
            return None
        support = Calibrated.learn(rows, seed)
        return cls(
            TravelReview.from_rows(rows, seed, support, "network"),
            Edges.learn(rows, seed),
        )

    def predict(self, image, prior):
        choices = self.review.options(image, int(prior.sum()))
        if not choices:
            return prior
        edge = self.edges.maps(image)["near"] & ~self.review.occupied(image)
        if any(not np.array_equal(m, edge) for m in choices.values()):
            raise ValueError("Alternative boundaries differ on a live warning")
        return choices["network"]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, *roots = sys.argv[1:]
    result = verify(
        Path(folder),
        int(seed),
        list(map(Path, roots)),
        int(index),
        review_factory=Comparison.fit,
    )
    reference = dict(
        map(json.loads, Path("travel_forecast_results.txt").read_text().splitlines())
    )[result[0]]
    expected = {k: v["reachable"] for k, v in reference[seed][2].items()}
    if expected != result[3]:
        raise ValueError("Live changes differ from replay")
    print(json.dumps(result, allow_nan=False))
