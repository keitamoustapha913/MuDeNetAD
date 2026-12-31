"""Refit the color and transition models and screen archived mask areas."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask
from material_boundary_review import BoundaryReview
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from normal_parts.role_vacancy_check import GROUPS


def screen(root, seed, areas, reviewer=BoundaryReview):
    review = reviewer.fit(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    paths = {
        group + "/" + p.stem: p
        for group in GROUPS
        for p in sorted((root / "test" / group).glob("*.png"))
    }
    if paths.keys() != areas.keys():
        raise ValueError("Unexpected photograph set")
    changes = {}
    if review is None:
        return changes
    for key, path in paths.items():
        if not areas[key]:
            continue
        image = read(path)
        patch = review.color(image)
        if patch is None or int(patch.sum()) != areas[key]:
            continue
        updated = review.predict(image, patch)
        if updated is patch:
            continue
        group = key.split("/")[0]
        truth = (
            load_mask(root, group, path, patch.shape)
            if group != "good"
            else patch & False
        )
        changes[key] = [count(mask, truth) for mask in (patch, updated)]
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", action="store_true")
    parser.add_argument("areas", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    reviewer = BoundaryReview
    if args.learned:
        from material_evidence import LearnedReview

        reviewer = LearnedReview
    for seed, products in json.loads(args.areas.read_text()).items():
        if {p.name for p in args.roots} != products.keys():
            raise ValueError("Unexpected product set")
        for root in args.roots:
            print(
                seed,
                root.name,
                json.dumps(screen(root, int(seed), products[root.name], reviewer)),
                flush=True,
            )
