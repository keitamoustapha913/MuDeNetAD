"""Refit the inspector without a product label and evaluate every test photograph."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .agreement_inspector import AgreementInspector
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .repeated_inspector_check import Selected


def run(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = AgreementInspector.learn(train, validation, seed)
    data = evaluate_detector(root, Selected(model))
    return {
        "route": model.route,
        "fits": len(model.models),
        "images": {
            k: [t, *v.get("selected", [0, 0])] for k, (t, v) in data["images"].items()
        },
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    report = run(Path(sys.argv[1]), int(sys.argv[2]))
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(report, f, allow_nan=False)
