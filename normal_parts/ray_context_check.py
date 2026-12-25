"""Fit normal role predictors and measure independent spatial vacancy masks."""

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
from .ray_context import compare
from .ray_inventory import RayInventory, prepare, sample
from .role_vacancy_check import GROUPS


def check(root, seed):
    normal = load_normals(root / "train/good")
    model = learn_landmarks(normal, seed, refine=True)
    shape = normal.shape[1:3]
    radius = getattr(model, "radius", 3) * max(shape) / 96

    def observe(images):
        profiles, points = [], []
        for im in images:
            p = model.locate(im)[0][:-1]
            profiles.append(prepare(sample(im, p, radius)[None])[0])
            points.append(p)
        return torch.stack(profiles), torch.tensor(
            np.stack(points), dtype=torch.float32
        )

    train, x = observe(normal)
    del normal
    val = load_normals(root / "validation/good")
    held, u = observe(val)
    net = RayInventory.fit(train, seed)

    def roles(data):
        return torch.from_numpy((net.measure(data)[0] > 0).astype("f"))

    y, v = roles(train), roles(held)
    losses, brier = compare((x, y), (u, v), seed)
    inventory = LandmarkInventory.learn(model, val)
    fixed = inventory is not None and inventory.fixed
    rows = {}
    if fixed:
        for group in GROUPS:
            for path in sorted((root / "test" / group).glob("*.png")):
                mask, _ = inventory.predict(read(path))
                if mask.any():
                    truth = (
                        load_mask(root, group, path, shape)
                        if group != "good"
                        else np.zeros(shape, bool)
                    )
                    rows[group + "/" + path.stem] = [
                        int(truth.sum()),
                        int((mask & truth).sum()),
                        int(mask.sum()),
                    ]
    return {
        "losses": losses,
        "brier": brier,
        "fixed": fixed,
        "images": rows,
        "target": int(y.sum(1).long().bincount().argmax()),
        "counts": v.sum(1).long().tolist(),
    }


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
