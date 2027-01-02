"""Compare global and local color alarms under identical calibration."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_local_palette import fit, options
from .shared_texture_consistency_report import add, summary


def run(root, seeds=(42, 7)):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    validation = (read(p) for p in sorted(root.glob("validation/good/*.png")))
    model = fit(images, validation, seeds)
    rows = {seed: {} for seed in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        predictions = dict(options(image, *model))
        label = path.parent.name
        shape = image.shape[:2]
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        for seed, masks in predictions.items():
            add(rows[seed], label, truth, masks)
    for seed in seeds:
        yield from summary(f"{root.name} {seed}", rows[seed])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root):
            print(line, flush=True)
