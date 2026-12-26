"""Audit where each final prediction originated using a single integrated fit."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .trace_inspector import TraceInspector


class Sources:
    def __init__(self, model):
        self.model = model
        self.limits = {
            "route": model.route,
            "thin": model.slender.limits,
            "texture": model.prior.outline.network.limits,
            "area": model.prior.outline.shape.limits["area"],
        }

    def masks(self, image):
        previous = self.model.prior.prior.predict(image)
        network = self.model.prior.outline.masks(image)
        texture = network.get("prefer", previous)
        thin = self.model.slender.masks(image)
        strong = thin.get("3_2")
        broad = thin.get("7_-2")
        out = {
            "previous": previous,
            "texture": texture,
            "final": self.model.predict(image),
        }
        if strong is not None and broad is not None:
            out["strong"] = strong
            out["broad"] = broad
        out.update(network)
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = TraceInspector.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, Sources(model))
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
