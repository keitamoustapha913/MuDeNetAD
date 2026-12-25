"""Measure both directions of material exchange in held-out good images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .material_extent import MaterialExtent
from .material_field_check import compare
from .variable_regions import regions


class Probe:
    def __init__(self, extent, detail):
        self.extent = extent
        self.detail = detail

    def predict(self, image, *, seed):
        result = self.extent.predict(image)
        if result is None and self.detail:
            result = self.extent.detail(image)
        return None if result is None else result[0]


def check(root, seed, *, detail=True, narrow=False, texture=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None:
        raise ValueError("No recurring primary landmarks")
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None or not inventory.fixed:
        raise ValueError("No fixed inventory")
    parts = regions(train, inventory, seed)
    if not parts:
        raise ValueError("No stable material regions")
    x, y = inventory.centers.astype(int).T
    mixed = [part for part in parts if not part[y, x].any()]
    if len(mixed) != 1:
        raise ValueError("This paired control requires one region without landmarks")
    part = mixed[0]
    other = np.logical_or.reduce(parts) & ~part
    if texture:
        from .region_texture import RegionTexture

        classifier = RegionTexture.learn(train, validation, other, part, seed)
        if classifier is None:
            raise ValueError("Insufficient texture training patches")
        held = load_normals(root / "test/good")
        return {
            "limit": classifier.limit,
            **{
                str(radius): compare(classifier, held, other, part, seed, radius=radius)
                for radius in (17, 34)
            },
        }
    model = MaterialExtent.learn(train, validation, part, other, seed, narrow=narrow)
    if model is None:
        raise ValueError("No stable material footprint")
    held = load_normals(root / "test/good")
    result = {"parameters": model.parameters()}
    probe = Probe(model, detail)
    for name, radius, square in (
        ("disk", 34, False),
        ("small", 17, False),
        ("square", 34, True),
    ):
        result[name] = {
            event: compare(
                probe, held, target, donor, seed, radius=radius, square=square
            )
            for event, target, donor in (("spill", other, part), ("gap", part, other))
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-detail", action="store_true")
    parser.add_argument(
        "--texture", action="store_true", help="Probe raw texture alone"
    )
    parser.add_argument("--narrow", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps(
            check(
                args.root,
                args.seed,
                detail=not args.no_detail,
                narrow=args.narrow,
                texture=args.texture,
            )
        )
    )
