"""Measure orientation recovery on normal pairs under simulated loss of contrast."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .paired_extent import PairedExtent
from .periodic_attachment import examples, scores, train


def evaluate(model, held, seed):
    """Use one fixed random assignment of smooth backgrounds across contrast levels."""
    rng = np.random.default_rng(seed)
    background = np.stack(
        [cv.blur(v, (7, 7)) for v in rng.permutation(held.reshape(-1, 41, 45))]
    ).reshape(held.shape)
    result = {}
    for opacity in (1.0, 0.5, 0.25, 0.1, 0.05, 0.0):
        blended = np.rint(held * opacity + background * (1 - opacity)).astype("uint8")
        s = scores(model, blended)
        result[str(opacity)] = int((s[:, 0] > s[:, 1]).sum())
    return result


def check(root, prior):
    # Only normal calibration metadata is needed. No test maps enter this control.
    report = json.loads((prior / "report.json").read_text())
    seed = report["seed"]
    box = report["paired_profiles"]["contrast_box"]
    size = report["attachment_end"]["size"]
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    images = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(images, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation)
    extent = PairedExtent.learn(inventory, box, images, validation, seed)
    if extent is None:
        raise ValueError("This control requires two stable normal lengths")
    offset = size[0] * inventory.radius * 3 / 8

    def pairs(rows):
        return np.stack([v for v, _ in examples(rows, inventory, extent, offset)])

    data = pairs(images)
    held = pairs(validation)
    invert = report.get("periodic_attachment", {}).get("invert", False)
    model = train(data, seed, invert=invert)
    return {
        "seed": seed,
        "training_pairs": len(data),
        "validation_pairs": len(held),
        "correct_by_opacity": evaluate(model, held, seed),
        "inverted_by_opacity": evaluate(model, 255 - held, seed),
        "invert": invert,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.prior), indent=2))
