"""Refit once per seed, sharing only the upstream prediction across three policies."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .color_majority import MajorityInspector
from .color_mass_gate import PeakInspector
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .island_appearance import IslandInspector


class Predictions:

    def __init__(self, model):
        self.model = model
        self.limits = {}

    def predict(self, image):
        return self.cached

    def masks(self, image):
        original = self.model.prior
        self.cached = original.primary(image)
        self.route = "cached"
        peak = PeakInspector(self, original.colors).predict(image)
        self.cached = MajorityInspector(self, original.colors).predict(image)
        selected = IslandInspector(self, self.model.appearance).predict(image)
        return {"peak": peak, "majority": self.cached, "island": selected}


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = IslandInspector.learn(train, val, seed)
    data = evaluate_detector(root, Predictions(model))
    return {
        name: {
            "route": model.route,
            "images": {
                k: [t, *v.get(name, [0, 0])] for k, (t, v) in data["images"].items()
            },
        }
        for name in ("peak", "majority", "island")
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    for seed in (42, 7):
        path = out / f"{root.name}-{seed}.json.xz"
        if path.exists():
            continue
        data = run(root, seed)
        with lzma.open(path.with_suffix(".tmp"), "wt") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        path.with_suffix(".tmp").replace(path)
        print(root.name, seed, flush=True)
