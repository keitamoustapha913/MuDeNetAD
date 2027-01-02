"""Compare whole objects with learned per-site occupancy ranges."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_regions import resize
from .shared_mobile_sites import Sites, amounts, chroma, discover, learn, objects
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def limits(rows):
    """Use the widest healthy relative deviations across all positions."""
    typical = np.median(rows, axis=0)
    if np.any(typical <= 0):
        raise ValueError("Unoccupied training site")
    relative = rows / typical
    return typical * relative.min(), typical * relative.max()


def outline(material, assignment, missing, crowded):
    extra = crowded[assignment] & material
    return missing[assignment] | (
        cv.dilate(extra.astype("B"), np.ones((3, 3), "B")) > 0
    )


def predict(x, model, bounds):
    material = x > model.cut
    ids = model.assignment
    centers = objects(material.astype("B"))[0]
    col, row = np.rint(centers).astype(int).T
    counts = np.bincount(ids[row, col], minlength=len(model.mass))
    mass = amounts(material, ids)
    low, high = bounds
    return {
        "centers": outline(material, ids, counts == 0, counts > 1),
        "fixed": model.predict(x),
        "learned": outline(material, ids, mass < low - 1e-8, mass > high + 1e-8),
    }


def evaluate(root):
    train = [chroma(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [chroma(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    if not train or not valid:
        raise ValueError(f"Missing healthy photos in {root}")
    cut, n, a, b, active = discover(train, valid)
    eligible = active and a == len(train) and b == len(valid)
    print(
        root.name,
        n,
        f"{a}/{len(train)}",
        f"{b}/{len(valid)}",
        int(eligible),
        flush=True,
    )
    if not eligible:
        return
    for seed in (42, 7):
        ids = learn(train, cut, n, seed)["neural"]
        model = Sites(train, valid, ids, cut)
        if not model.active:
            print(root.name, seed, "unstable")
            continue
        bounds = limits(np.stack([amounts(x > cut, ids) for x in train + valid]))
        rows = {}
        for path in sorted(root.glob("test/*/*.png")):
            image = read(path)
            shape = image.shape[:2]
            outputs = predict(chroma(image), model, bounds)
            label = path.parent.name
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(rows, label, truth, {k: resize(v, shape) for k, v in outputs.items()})
        for method, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "logical_anomalies"
                ]
            )
            print(root.name, seed, method, recount(group), f"{avg:.3f}", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for folder in sys.argv[1:]:
        evaluate(Path(folder))
