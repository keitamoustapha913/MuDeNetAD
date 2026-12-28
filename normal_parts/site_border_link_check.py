"""Compare foreground estimators with and without whole-image annotations."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_border_link import BorderLink
from .site_mass_geometry_check import summarize


def check(root, rotate=False, modes=("chroma", "border", "centered")):
    def orient(a):
        return np.ascontiguousarray(np.rot90(a, axes=(-3, -2))) if rotate else a

    train = orient(load_normals(root / "train/good"))
    validation = orient(load_normals(root / "validation/good"))
    for seed in (42, 7):
        for mode in modes:
            model = BorderLink.learn(train, validation, seed, mode=mode)
            prefix = (root.name, seed, mode)
            if model is None:
                print(*prefix, "abstain", flush=True)
                continue
            print(*prefix, model.bridge.axis, model.minimum, flush=True)
            records = {}
            for path in sorted(root.glob("test/*/*.png")):
                image = read(path)
                group = path.parent.name
                truth = (
                    np.zeros(image.shape[:2], bool)
                    if group == "good"
                    else load_mask(root, group, path, image.shape[:2])
                )
                for label, mask in model.options(orient(image)).items():
                    mask = np.rot90(mask, -1) if rotate else mask
                    row = (
                        group == "good",
                        group == "logical_anomalies",
                        mask.sum(),
                        truth.sum(),
                        (mask & truth).sum(),
                    )
                    records.setdefault(label, []).append(row)
                    if not truth.all():
                        records.setdefault(label + "_partial", []).append(row)
            for label, rows in records.items():
                print(*prefix, label, summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["chroma", "border", "centered"])
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(args.root, args.rotate, args.modes)
