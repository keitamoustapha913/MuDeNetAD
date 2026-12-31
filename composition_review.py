"""Use learned material and divider reviews together on one fitted scene."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import torch

from absence_neighbors import NeighborReview
from divider_edges import EdgeReview
from divider_motion import DividerReview
from material_boundary_review import fit_reviewed_scenes
from material_evidence import LearnedReview
from normal_parts.live_evaluate import report
from normal_parts.live_inventory_check import measure


@dataclass
class CompositionReview:
    shift: LearnedReview | None
    absence: NeighborReview
    divider: DividerReview | None

    divider_type = DividerReview

    @classmethod
    def fit(cls, train, valid, seed):
        return cls(
            LearnedReview.fit(train, valid, seed),
            NeighborReview.fit(train, valid, seed),
            cls.divider_type.fit(train, valid, seed),
        )

    def predict(self, image, prior):
        if not prior.any():
            return prior
        # All reviewers must inspect the same mask. Only a verified divider
        # can move an outline. Preserve any extra material evidence separately.
        result = prior if self.divider is None else self.divider.predict(image, prior)
        for review in (self.shift, self.absence):
            if review is not None:
                result = result | (review.predict(image, prior) & ~prior)
        return result


class EdgeCompositionReview(CompositionReview):
    divider_type = EdgeReview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--edges",
        action="store_true",
        help="Learn both divider edges from healthy profiles",
    )
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Use distinct collection names")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    reviewer = EdgeCompositionReview if args.edges else CompositionReview
    models = fit_reviewed_scenes(args.roots, args.seed, reviewer)
    rows = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, models, strict=True)
    }
    print(json.dumps({"seed": args.seed, **report(rows)}, allow_nan=False))
