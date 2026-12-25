"""Measure complementary role discovery and test masks with fresh landmark fits."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .ray_inventory import RayInventory, inspect, prepare, sample
from .role_vacancy_check import GROUPS


def check(root, seed, *, fine=False):
    normal = load_normals(root / "train/good")
    model = learn_landmarks(normal, seed, refine=True)
    shape = normal.shape[1:3]
    radius = getattr(model, "radius", 3) * max(shape) / 96

    def observe(ims):
        profiles, denser, points = [], [], []
        for im in ims:
            p = model.locate(im)[0][:-1]
            points.append(p)
            rays = sample(im, p, radius, angles=144 if fine else 72)
            if fine:
                denser.append(prepare(rays[None])[0])
                rays = rays[:, ::2].copy()
            profiles.append(prepare(rays[None])[0])
        return torch.stack(profiles), torch.stack(denser) if fine else None, points

    train, train_fine, _ = observe(normal)
    del normal
    val, val_fine, _ = observe(load_normals(root / "validation/good"))
    paths = [
        p for group in GROUPS for p in sorted((root / "test" / group).glob("*.png"))
    ]
    test, test_fine, points = observe(read(p) for p in paths)
    evidence = {}
    methods = {}
    for name in ("fixed", "shuffled", "learned"):
        net = RayInventory.fit(
            train, seed, shuffled=name == "shuffled", fixed=name == "fixed"
        )
        evidence[name], methods[name] = inspect(
            net, train, val, test, points, shape, radius
        )
    if fine:
        evidence["denser"], methods["denser"] = inspect(
            net, train, val_fine, test_fine, points, shape, radius
        )
        for name in ("fine_fixed", "fine_shuffled", "refit"):
            dense = RayInventory.fit(
                train_fine,
                seed,
                fixed=name == "fine_fixed",
                shuffled=name == "fine_shuffled",
            )
            evidence[name], methods[name] = inspect(
                dense, train_fine, val_fine, test_fine, points, shape, radius
            )
    rows = {}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        maps = {}
        for name, predict in methods.items():
            count, mask = predict(i)
            maps[name] = [count, int((truth & mask).sum()), int(mask.sum())]
        rows[group + "/" + path.stem] = [int(truth.sum()), maps]
    return {"count": int(train.size(1)), "evidence": evidence, "images": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed, fine=args.fine) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
