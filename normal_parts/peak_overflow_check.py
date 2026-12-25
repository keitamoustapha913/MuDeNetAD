"""Keep fixed alarm decisions while resolving surplus and missing positions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .peak_overflow import candidates, duplicates, learn
from .slot_density import align, footprints


def check(root, seed, *, surface=False):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    shape = train.shape[1:3]
    val = load_normals(root / "validation/good")
    inv = LandmarkInventory.learn(model, val)
    if inv is None or not inv.fixed:
        return {}

    def matched(images):
        return align(
            np.stack([np.column_stack(model.locate(im)) for im in images]), inv
        )

    a, b = matched(train), matched(val)
    if surface:
        from .peak_surface import learn as learn_surface
        from .peak_surface import trace

        points = np.stack([model.locate(im)[0][:-1] for im in train])
        foreground = learn_surface(train, points, inv.radius, seed)
    del train, val
    masks = footprints(a, b, inv.centers, shape, inv.radius, seed)["learned"]
    classify = learn(a, inv.centers, inv.radius, seed)

    def draw(points):
        mask = np.zeros(shape, np.uint8)
        for p in points:
            cv.circle(mask, tuple(np.rint(p).astype(int)), round(inv.radius), 1, -1)
        return mask.astype(bool)

    def vacancy(missing):
        if not len(missing):
            return np.zeros(shape, bool)
        return masks[cdist(missing, inv.centers).argmin(1)].any(0)

    images = {}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            raw, scores = model.locate(im)
            missing, extra = inv.violations(raw, scores)
            if not extra:
                continue
            short = raw[scores >= inv.threshold]
            full = candidates(inv, im)
            new_missing, new_extra = inv.violations(
                full, np.full(len(full), inv.threshold)
            )
            v = vacancy(missing)
            w = vacancy(new_missing)
            normal = draw(extra)
            expanded = draw(new_extra)
            both = duplicates(full, new_extra, classify(full))
            nearest = duplicates(full, new_extra, cdist(full, inv.centers).argmin(1))
            predictions = {
                "original": v | normal,
                "vacant": v,
                "extra": normal,
                "longer": w | expanded,
                "short_net": v | draw(duplicates(short, extra, classify(short))),
                "nearest": w | draw(nearest),
                "learned": w | draw(both),
            }
            if surface:
                obj, disk = trace(im, both, inv.radius, foreground)
                predictions.update(surface=w | obj, resized=w | disk)
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                len(full) - len(short),
                len(new_missing),
                len(new_extra),
                len(both),
                {
                    m: [int((mask & truth).sum()), int(mask.sum())]
                    for m, mask in predictions.items()
                },
            ]
    return images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--surface", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed, surface=args.surface) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
