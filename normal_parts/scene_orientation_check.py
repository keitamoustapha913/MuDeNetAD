"""Check actual detector inputs after independent quarter turns of held-out photos."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals, read
from .mark_frame import thumbnail
from .role_vacancy_check import GROUPS
from .scene_orientation import SceneOrientation, directions


def check(model, paths):
    count = 0
    wrong = {key: [0] * 4 for key in ("mean", "standardized", "aligned")}
    stress = [0, 0]
    uncorrected = [0, 0]
    for path in paths:
        image = read(path)
        count += 1
        for turn in range(4):
            observed = np.ascontiguousarray(np.rot90(image, turn))
            view = thumbnail(observed)
            choices = directions(model.shape, observed.shape[:2])
            views = np.stack([np.rot90(view, k) for k in choices]).astype("f")
            delta = views - model.mean
            for name, cost in [
                ("mean", delta**2),
                ("standardized", np.log1p((delta / model.scale) ** 2)),
            ]:
                undo = choices[int(cost.mean((1, 2, 3)).argmin())]
                wrong[name][turn] += int((turn + undo) % 4 != 0)
            aligned, undo = model.align(observed)
            wrong["aligned"][turn] += int(
                (turn + undo) % 4 != 0 or not np.array_equal(aligned, image)
            )
            if turn == 0:
                for j, gain in enumerate((0.6, 1.4)):
                    shifted = (views * gain).clip(0, 255)
                    error = (shifted - model.mean) / model.scale
                    costs = np.log1p(error**2).mean((1, 2, 3))
                    uncorrected[j] += int(costs.argmin() != 0)
                    stress[j] += int(model.cost(shifted).argmin() != 0)
    if not count:
        raise ValueError("No photos")
    return {
        "photos": count,
        "incorrect": wrong,
        "thumbnail_exposure_errors": stress,
        "uncorrected_exposure_errors": uncorrected,
    }


def audit(root):
    model = SceneOrientation.fit(load_normals(root / "train/good"))
    return {
        folder: check(model, sorted((root / folder).glob("*.png")))
        for folder in ["validation/good", *(f"test/{g}" for g in GROUPS)]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    for root in args.roots:
        print(json.dumps([root.name, audit(root)]), flush=True)
