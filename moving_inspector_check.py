"""Fit from normal images, then measure each independent image prediction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_inspector import MovingInspector, prepare
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    data = prepare(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if data is None:
        return None
    models = {str(seed): MovingInspector(data, seed) for seed in (42, 7)}
    result = {seed: {} for seed in models}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        masks = {seed: model.predict(image) for seed, model in models.items()}
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for seed, mask in masks.items():
            result[seed][group + "/" + path.stem] = score(mask, truth)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
