"""Refit moving surface networks and compare their independently calibrated outlines."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_curved import Curved
from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.warning_cache import score


def combine(a, b):
    if a.shape != b.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError("Expected aligned binary masks")
    return {
        "42": a,
        "7": b,
        "intersection": a & b,
        "agreement": a | b if (a & b).any() else np.zeros_like(a),
    }


class Consensus:
    def __init__(self, train, valid):
        self.models = []
        small = downsample(train)
        for seed in (42, 7):
            support = discover(fit(small, seed), train)
            self.models.append(Curved.learn(support, train, valid, seed))

    def options(self, image):
        blank = np.zeros(image.shape[:2], bool)
        return combine(
            *(
                model.options(image, blank)[-1] if model is not None else blank
                for model in self.models
            )
        )

    def predict(self, image, prior):
        return prior if prior.any() else self.options(image)["agreement"]


def eligible(product):
    keys = set()
    for seed in (42, 7):
        for p, k, _, _, _, _, a in map(
            str.split, Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        ):
            if p == product and int(a) == 0:
                keys.add(k)
    if not keys:
        raise ValueError("No matching baseline")
    return sorted(keys)


def check(root):
    model = Consensus(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    keys = eligible(root.name)
    rows = {}
    fitted = [m is not None for m in model.models]
    if any(fitted):
        for k in keys:
            path = root / "test" / (k + ".png")
            im = read(path)
            masks = model.options(im)
            if any(m.any() for m in masks.values()):
                truth = (
                    load_mask(root, path.parent.name, path, im.shape[:2])
                    if path.parent.name != "good"
                    else np.zeros(im.shape[:2], bool)
                )
                rows[k] = {mode: score(m, truth) for mode, m in masks.items()}
    return [root.name, fitted, len(keys), rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
