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
from .site_texture_loss import TextureLoss, edit


def simulate(image, region, rng):
    h, w = image.shape[:2]
    points = 4 * np.argwhere(region) + 2
    points = points[((points >= 48) & (points + 48 <= (h, w))).all(1)]
    if not len(points):
        return None
    y, x = points[rng.integers(len(points))]
    window = np.s_[y - 48 : y + 48, x - 48 : x + 48]
    changed = image.copy()
    truth = np.zeros((h, w), bool)
    changed[window], truth[window] = edit(image[window], rng)
    return changed, truth


def compare(model, images, seed):
    rng = np.random.default_rng(seed)
    direct = replace(model, net=None)
    scores = []
    for region in model.regions:
        for image in images:
            case = simulate(image, region, rng)
            if case is None:
                continue
            changed, truth = case
            row = []
            for method in (direct, model):
                pred = method.predict(changed, np.zeros_like(truth))
                row.append(200 * (truth & pred).sum() / (truth.sum() + pred.sum()))
            scores.append(row)
    if not scores:
        return None
    return len(scores), np.count_nonzero(scores, axis=0), np.mean(scores, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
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
            print(seed, compare(model, validation, seed + 1000))
