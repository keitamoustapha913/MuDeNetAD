"""Compare vacancy decisions over the same original and translated test images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .inventory_context import JointVacancy
from .role_camera_check import translate
from .role_mass import RoleMass
from .role_scan import RoleScan
from .role_vacancy_check import GROUPS, translate_mask
from .stationary import Stationary
from .vacancy import Vacancy


def check(root, seed, rows=None):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    if rows is None:
        detector = learn_landmarks(train, seed, refine=True)
        rows = {"radius": getattr(detector, "radius", 3)}
        for name, images in (("train", train), ("val", validation)):
            rows[name] = np.stack(
                [np.column_stack(detector.locate(im)) for im in images]
            )
    radius = float(rows["radius"])
    vacancy = Vacancy.learn(train, validation, rows["train"], rows["val"], radius, seed)
    if vacancy is None:
        return {"usable": False}
    scan = RoleScan.fit(vacancy, train, rows["train"], seed)
    mass = RoleMass.fit(scan, train, rows["train"], radius, seed)
    a = mass.assignments["learned"]
    if a is None or a.threshold(a.high) is None:
        return {"usable": False}
    stationary = Stationary.learn(train, validation, seed)
    model = JointVacancy.fit(scan, mass, stationary, train, seed)
    out = {"usable": True, "train_limits": model.train_limits, "conditions": {}}
    for percent, draw in ((0, seed), (10, seed), (8, 501), (12, 502)):
        rng = np.random.default_rng(draw)
        size = np.rint(np.array(train.shape[1:3][::-1]) * (percent / 100)).astype(int)
        shifts = rng.choice([-1, 1], (len(validation), 2)) * size
        limits = model.calibrate(
            [translate(im, d) for im, d in zip(validation, shifts, strict=True)]
        )
        if limits is None:
            raise ValueError("Normal calibration rejected this shift")
        result = {"draw": draw, "limits": limits, "images": {}}
        for group in GROUPS:
            paths = sorted((root / "test" / group).glob("*.png"))
            for path, d in zip(
                paths, rng.choice([-1, 1], (len(paths), 2)) * size, strict=True
            ):
                image = read(path)
                truth = (
                    load_mask(root, group, path, image.shape[:2])
                    if group != "good"
                    else np.zeros(image.shape[:2], bool)
                )
                truth = translate_mask(truth, d)
                item = {"foreground": int(truth.sum())}
                for key, (mask, roles) in model.predict(
                    translate(image, d), limits
                ).items():
                    item[key] = [int((mask & truth).sum()), int(mask.sum()), roles]
                result["images"][group + "/" + path.stem] = item
        out["conditions"][str(percent)] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in args.seeds} for r in args.roots},
            allow_nan=False,
        )
    )
