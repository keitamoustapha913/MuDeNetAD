"""Audit faint-part proposals independently of the incoming detector mask."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .extent_sets import modes, proposals
from .periodic_response import response
from .site_dim_span import bank, overlays
from .site_inventory import Inventory
from .site_inventory_edges import interior


def audit(review, validation, examples):
    def direct(im):
        return response(im, review.box, review.ceiling)

    limit = max(direct(im)[0] for im in validation)
    result = {}
    for name, predict, threshold in (
        ("periodic", direct, limit),
        ("periodic_strict", direct, 1.5 * limit),
        ("learned", review.measure, review.limit),
    ):
        hits = alarms = 0
        total = 0.0
        for image, truth in examples:
            score, mask = predict(image)
            if score <= threshold or mask is None:
                continue
            alarms += 1
            overlap = int((mask & truth).sum())
            hits += int(overlap > 0)
            total += 2 * overlap / (int(mask.sum()) + int(truth.sum()))
        result[name] = (alarms, hits, round(100 * total / len(examples), 3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    examples = None
    for seed in (42, 7):
        model = Inventory.learn(train, validation, seed, dim_span=True)
        if model is None or model.dim_span is None:
            raise ValueError("No mobile pair model available for this dataset")
        if examples is None:
            sizes = modes([proposals(im) for im in train[::8]])
            parts = bank(validation, sizes)
            if not parts:
                raise ValueError("No aligned validation pairs")
            region = interior(model.model.compact, 4)
            generated = overlays(
                validation, parts, model.model.span, region, 42, opacity=0.3
            )
            examples = [(im, mask > 0.5) for im, mask in generated]
        print(
            seed,
            len(examples),
            "alarms, overlaps, mean Dice (%)",
            audit(model.dim_span, validation, examples),
            flush=True,
        )


if __name__ == "__main__":
    main()
