"""Refit normal component models and compare ring checks before detector fusion."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .component_surface import ComponentSurface
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .materials import coverage_level
from .nested import NestedInventory
from .ring_color import INTERIOR, RingSurface, localize, refine
from .variable_regions import regions


def discover(train, validation, seed, *, surface=RingSurface):
    detector = learn_landmarks(train, seed, refine=True)
    layout = LandmarkInventory.learn(detector, validation, fixed=True)
    parts = regions(train, layout, seed)
    x, y = layout.centers.astype(int).T
    level, _ = coverage_level(train)
    for part in parts:
        if part[y, x].any():
            discovered = NestedInventory.discover(train, part, level, seed)
            if discovered is not None:
                obj, _, types = discovered
                obj.surface = ComponentSurface(int(types.max()) + 1)
                yield surface.learn(obj, train, validation, seed)


def compare(models, image):
    results = {
        name: np.zeros(image.shape[:2], "uint8")
        for name in ("small", "large", "both", "radial", "refined")
    }
    for surface in models:
        found = surface.inventory.components(image)
        if found is None:
            continue
        for row, kind in zip(*found, strict=True):
            model = surface.models.get(int(kind))
            if model is None:
                continue
            crop = surface.inventory.surface.crop(image, row, kind)
            fields = model.fields(crop)
            both = fields.min(0)
            x, y, r = row

            def project(key, mask, x=x, y=y, r=r):
                size = mask.shape[0] / 2
                transform = np.float32([[r / size, 0, x - r], [0, r / size, y - r]])
                results[key] |= cv.warpAffine(
                    np.uint8(mask),
                    transform,
                    image.shape[1::-1],
                    flags=cv.INTER_NEAREST,
                )

            for key, score in zip(
                ("small", "large", "both"), (*fields, both), strict=True
            ):
                project(key, (score > 1) & INTERIOR)
            mask = localize(both, model.alarm, model.floor)
            if mask is not None:
                project("radial", mask)
                project("refined", refine(crop, mask))
    return results


def audit(root, baseline, seed, surface, measure, label):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    models = list(discover(train, validation, seed, surface=surface))
    counts = {}
    for key, (_, predicted, truth) in baseline["counts"].items():
        if predicted:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        proposals = measure(models, image)
        gt = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if truth
            else np.zeros(image.shape[:2], bool)
        )
        for method, mask in proposals.items():
            items = counts.setdefault(method, {})
            if mask.any():
                items[key] = [int((mask & gt).sum()), int(mask.sum()), int(gt.sum())]
    return {label: [s.report() for s in models], "counts": counts}


def check(root, baseline, seed):
    return audit(root, baseline, seed, RingSurface, compare, "scales")


def main(check, description):

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    records = json.loads(args.baseline.read_text())["runs"][args.root.name]
    print(
        json.dumps(
            {str(s): check(args.root, records[str(s)], s) for s in args.seeds},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main(check, __doc__)
