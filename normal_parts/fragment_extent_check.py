"""Measure correction of real prior masks and synthetic mask errors on normal crops."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .component_shadow import ShadowContext
from .data import load_normals, read
from .fragment_extent import alternatives, train_models
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def measure(models, observations):
    images = {}
    for key, image, mask, truth in observations:
        _, _, w, h = cv.boundingRect(np.uint8(mask))
        changes = {}
        if mask.any() and max(w, h) <= 192:
            for name, model in models.items():
                for mode, m in alternatives(model, image, mask).items():
                    changes[name + "_" + mode] = count(m, truth)
            for radius in (1, 2, 3, 4):
                kernel = cv.getStructuringElement(
                    cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2
                )
                changes[f"dilate{radius}"] = count(
                    cv.dilate(np.uint8(mask), kernel) > 0, truth
                )
        images[key] = [count(mask, truth), w, h, changes]
    return images


def evaluate(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    prior = ShadowContext.learn(train, val, seed)
    models, report = train_models(train, val, seed)

    def observations():
        for group in GROUPS:
            for path in sorted((root / "test" / group).glob("*.png")):
                image = read(path)
                mask = prior.predict(image)
                truth = (
                    load_mask(root, group, path, mask.shape)
                    if group != "good"
                    else np.zeros_like(mask)
                )
                yield group + "/" + path.stem, image, mask, truth

    return {
        "probe": report,
        "images": measure(models, observations()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(args.root, args.seed), allow_nan=False, separators=(",", ":")
        )
    )
