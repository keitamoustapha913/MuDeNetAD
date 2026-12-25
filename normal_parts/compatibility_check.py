"""Audit agreement after independent local clustering using only good images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .landmark_pair import LandmarkPair


def evaluate(relation, held, modes):
    """Replace only the final observation by each other available code."""
    variants = np.repeat(held, modes - 1, axis=0)
    variants[:, -1] = (
        variants[:, -1] + np.tile(np.arange(1, modes), len(held))
    ) % modes

    def summary(accept):
        return {
            "normal_accepted": int(accept(held).sum()),
            "substitutions_rejected": int((~accept(variants)).sum()),
        }

    return {
        "normal": len(held),
        "substitutions": len(variants),
        "numeric_equality": summary(lambda x: np.ptp(x, axis=1) == 0),
        "learned": summary(relation.accepts),
    }


def audit(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    inventory = LandmarkInventory.learn(
        learn_landmarks(train, seed, refine=True), validation
    )
    pair = LandmarkPair.learn(inventory, train, validation, seed)
    if pair is None:
        raise ValueError("No reliable three-view relation")
    rows = []
    for im in validation:
        item = pair.observe(*pair.locate(im))
        rows.append([*pair.net.classify(item.features), item.kind])
    return evaluate(pair.relation, np.asarray(rows), len(pair.heights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(audit(args.root, args.seed)))
