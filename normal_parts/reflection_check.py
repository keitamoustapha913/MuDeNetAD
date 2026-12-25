"""Check how local and uniform dimming affect a paired reflection model."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .paired_extent import PairedExtent
from .paired_profiles import PairedProfiles
from .paired_reflection import PairedReflection, encode, profiles, views


@torch.no_grad()
def compare(model, validation):
    crops = [
        crop
        for image in validation
        for crop, _, _ in views(image, model.inventory, model.extent)
    ]
    clean = torch.from_numpy(profiles(crops, model.size))
    partial = clean.clone()
    partial[:, clean.shape[1] // 2 :] *= 0.6

    def alarms(x):
        return int((model.net(encode(x, model.width)) > model.limit).sum())

    return {
        "profiles": len(crops),
        "limit": model.limit,
        "intact": alarms(clean),
        "uniform": alarms(clean * 0.6),
        "partial": alarms(partial),
    }


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None:
        return None
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None:
        return None
    pair = PairedProfiles.learn(inventory, train, validation, seed)
    if pair is None:
        return None
    extent = PairedExtent.learn(inventory, pair.box, train, validation, seed)
    if extent is None:
        return None
    model = PairedReflection.learn(inventory, extent, train, validation, seed)
    return compare(model, validation) if model is not None else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(check(args.root, args.seed), indent=2, allow_nan=False))
