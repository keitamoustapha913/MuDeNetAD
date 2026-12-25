"""Measure masked landmark predictions on independent normal photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_targets import correspondence
from .partner_completion import MaskedGeometry


def assign(points, centers):
    """Match independently and exclude images with ambiguous or unfilled roles."""
    labels = np.linalg.norm(points[:, :, None] - centers, axis=-1).argmin(2)
    order = labels.argsort(1)
    complete = (np.sort(labels, axis=1) == np.arange(len(centers))).all(1)
    return points[np.arange(len(points))[:, None], order][complete]


def compare(train, validation, test, seed):
    centers = np.median(correspondence(train), axis=0)
    fit, check, held = [assign(x, centers) for x in (train, validation, test)]
    result = {
        "roles": len(centers),
        "training": len(fit),
        "validation": len(check),
        "evaluated": len(held),
        "available": len(test),
    }
    if (
        len(fit) < 0.9 * len(train)
        or len(check) < 0.9 * len(validation)
        or not len(held)
    ):
        return {**result, "status": "ambiguous"}
    model = MaskedGeometry.learn(fit, check, seed)
    if model is None:
        return {**result, "status": "no_transfer"}

    def predict(rows):
        return np.stack(
            [[model.complete(row, j) for j in range(len(centers))] for row in rows]
        )

    def error(pred):
        return float(np.sqrt(np.mean(np.sum((held - pred) ** 2, axis=2))))

    rng = np.random.default_rng(seed)
    shuffled = np.stack([rng.permutation(col) for col in held.transpose(1, 0, 2)], 1)
    return dict(
        **result,
        status="selected",
        features=int(model.selected.sum()),
        mean_rmse=error(model.mean),
        masked_rmse=error(predict(held)),
        shuffled_rmse=error(predict(shuffled)),
    )


def run(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    if model is None:
        return {"status": "no_landmarks"}

    def positions(images):
        return np.stack([model.locate(im)[0][: model.count] for im in images])

    return compare(
        positions(train),
        positions(load_normals(root / "validation/good")),
        positions(load_normals(root / "test/good")),
        seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed)))
