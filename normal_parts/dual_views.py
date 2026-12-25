"""Measure whether a weak last landmark persists across reflections and shifts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals, read


def responses(model, image):
    # Offset the sampling grid by half a cell at the detector's 96-pixel scale.
    step = round(max(image.shape[:2]) / 192)
    padded = cv.copyMakeBorder(image, step, 0, step, 0, cv.BORDER_REFLECT)
    shifted = (padded[:-step, step:], padded[step:, :-step], padded[:-step, :-step])
    return [
        float(model.locate(view)[1][-2])
        for view in (
            image,
            cv.flip(image, 1),
            cv.flip(image, 0),
            cv.flip(image, -1),
            *shifted,
        )
    ]


def run(root, seed):
    model = learn_landmarks(load_normals(root / "train/good"), seed, refine=True)
    val = [responses(model, im) for im in load_normals(root / "validation/good")]
    images = {
        group + "/" + p.stem: responses(model, read(p))
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    }
    return {"val": val, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
