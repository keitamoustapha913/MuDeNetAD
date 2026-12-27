"""Recount compact surplus boundaries at discovered stationary sites."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_border import options
from .site_piece import learn
from .site_route import candidate


def run(root, count):
    model = learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), count
    )
    if model is None:
        return None
    print(root.name, model[:4], model[-1])
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        proposal = options(model, im)
        key = p.parent.name + "/" + p.stem
        rows[key] = None
        if proposal is not None:
            masks = proposal
            t = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            rows[key] = [
                [0 if t is None else int((t & m).sum()), int(m.sum())] for m in masks
            ]
            print(key, 0 if t is None else t.sum(), rows[key])
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    routes = archive("site_set")
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five collections")
    data = {}
    for root in roots:
        info = routes[root.name][0]
        route = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[root.name] = run(root, info["count"]) if route == "stationary" else None
    with lzma.open("normal_parts_site_border.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
