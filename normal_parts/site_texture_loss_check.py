"""Compare direct and learned boundaries on held-out simulated edits."""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_material_codes import MaterialCodes
from .site_region_inventory import clean_parts
from .site_texture_alarm import TextureAlarm
from .site_texture_loss import TextureLoss, edit


def irregular(patch, rng):
    """Cover an irregular patch with a low-detail version of its surroundings."""
    angles = np.arange(12) * np.pi / 6
    radii = rng.uniform(10, 32, len(angles))
    vertices = np.stack((np.cos(angles), np.sin(angles)), axis=1) * radii[:, None] + 48
    mask = cv.fillPoly(
        np.zeros(patch.shape[:2], "B"), [np.rint(vertices).astype("i")], 1
    )
    smooth = cv.GaussianBlur(patch, (0, 0), rng.uniform(4, 10))
    alpha = cv.GaussianBlur(mask.astype("f"), (0, 0), 1.0)[..., None]
    return np.rint(smooth * alpha + patch * (1 - alpha)).astype("B"), mask


def simulate(image, region, rng, transform=edit):
    h, w = image.shape[:2]
    points = 4 * np.argwhere(region) + 2
    points = points[((points >= 48) & (points + 48 <= (h, w))).all(1)]
    if not len(points):
        return None
    y, x = points[rng.integers(len(points))]
    window = np.s_[y - 48 : y + 48, x - 48 : x + 48]
    changed = image.copy()
    truth = np.zeros((h, w), bool)
    changed[window], truth[window] = transform(image[window], rng)
    return changed, truth


def compare(model, images, seed, additional=(), transform=edit):
    rng = np.random.default_rng(seed)
    direct = replace(model, net=None)
    scores = []
    for region in model.regions:
        for image in images:
            case = simulate(image, region, rng, transform)
            if case is None:
                continue
            changed, truth = case
            row = []
            for method in (direct, model, *additional):
                pred = method.predict(changed, np.zeros_like(truth))
                row.append(200 * (truth & pred).sum() / (truth.sum() + pred.sum()))
            scores.append(row)
    if not scores:
        return None
    return len(scores), np.count_nonzero(scores, axis=0), np.mean(scores, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--alarms", action="store_true")
    parser.add_argument("--irregular", action="store_true")
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    for seed in (42, 7):
        materials = MaterialCodes.learn(train, validation, seed)
        if materials is None:
            continue
        model = TextureLoss.learn(clean_parts(materials.parts), train, validation, seed)
        if model is not None:
            alarms = []
            if args.alarms:
                for mode in ("neural", "paired", "fused"):
                    alarms.append(
                        TextureAlarm.learn(
                            clean_parts(materials.parts),
                            train,
                            validation,
                            seed,
                            mode,
                        )
                    )
            print(seed, compare(model, validation, seed + 1000, alarms))
            if args.irregular:
                print(
                    seed,
                    "irregular",
                    compare(model, validation, seed + 2000, alarms, irregular),
                )
