"""Measure sensitivity to the contrast networks' seed with discovery frozen."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .contrast_surface import ContrastSurface
from .data import load_normals, read
from .ring_color_check import discover


class InventoryOnly:
    @staticmethod
    def learn(inventory, train, validation, seed):
        return inventory


def repeat(root, baseline, discovery_seed, seeds):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    inventories = list(
        discover(train, validation, discovery_seed, surface=InventoryOnly)
    )
    if not inventories:
        raise ValueError("No component inventories found")
    result = {}
    for seed in seeds:
        models = [
            ContrastSurface.learn(inv, train, validation, seed) for inv in inventories
        ]
        counts = {}
        for key, (_, _, foreground) in baseline["counts"].items():
            path = root / "test" / (key + ".png")
            image = read(path)
            for model in models:
                mask = model.predict(image)
                if mask is None:
                    continue
                overlap = 0
                if foreground:
                    truth = load_mask(root, path.parent.name, path, mask.shape)
                    overlap = int((mask & truth).sum())
                counts[key] = [overlap, int(mask.sum()), foreground]
                break
        result[str(seed)] = counts
    return {
        "discovery_seed": discovery_seed,
        "images": len(baseline["counts"]),
        "active": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--discovery-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 19, 123, 2026])
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    data = json.loads(args.baseline.read_text())["runs"][args.root.name][
        str(args.discovery_seed)
    ]
    print(
        json.dumps(
            repeat(args.root, data, args.discovery_seed, args.seeds), allow_nan=False
        )
    )
