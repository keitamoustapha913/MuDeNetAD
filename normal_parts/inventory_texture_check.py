"""Fit normal inventories and compare texture after explaining known parts."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .dual_inventory import DualInventory
from .fine_surface_check import evaluate_detector
from .inventory_texture import InventoryTexture


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    inventory = DualInventory.learn(train, val, seed, check_surplus=True)
    model = InventoryTexture.learn(inventory, train, val, seed)
    if model is None:
        raise ValueError("No paired mobile supports")
    print(model.limits, flush=True)
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    data = run(root, seed)
    with lzma.open(Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
