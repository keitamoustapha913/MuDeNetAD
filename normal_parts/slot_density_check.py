"""Refit normal landmarks and vary only the projection for unoccupied positions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .slot_density import align, footprints


def check(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    shape = train.shape[1:3]
    val = load_normals(root / "validation/good")
    inv = LandmarkInventory.learn(model, val)
    if inv is None or not inv.fixed:
        return {"areas": {}, "images": {}}

    def matched(images):
        return align(
            np.stack([np.column_stack(model.locate(im)) for im in images]), inv
        )

    a, b = matched(train), matched(val)
    del train, val
    masks = footprints(a, b, inv.centers, shape, inv.radius, seed)
    areas = {m: v.sum((1, 2)).tolist() for m, v in masks.items()}
    images = {}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            missing, extra = inv.violations(*model.locate(im))
            if not missing and not extra:
                continue
            ids = [
                int(np.linalg.norm(inv.centers - p, axis=1).argmin()) for p in missing
            ]
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )

            def disk(points):
                mask = np.zeros(shape, np.uint8)
                for p in points:
                    cv.circle(
                        mask, tuple(np.rint(p).astype(int)), round(inv.radius), 1, -1
                    )
                return mask.astype(bool)

            def counts(mask, truth=truth):
                return [int((mask & truth).sum()), int(mask.sum())]

            fixed = disk(extra)
            results = {"original": counts(disk(missing + extra))}
            for name, v in masks.items():
                results[name] = counts(fixed | v[ids].any(0))
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                ids,
                len(extra),
                results,
            ]
    return {"areas": areas, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
