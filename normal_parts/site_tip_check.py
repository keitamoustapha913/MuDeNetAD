import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_route import candidate
from .site_tip import evidence, learn


def run(root):
    fit = learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    if fit is None:
        raise ValueError("Missing stationary profile")
    print(fit[-1], len(fit[2]), fit[1].geometry.cut, flush=True)
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        opts = evidence(fit, im)
        key = p.parent.name + "/" + p.stem
        rows[key] = None
        if opts is not None:
            t = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            rows[key] = {
                n: [int((m & t).sum()) if t is not None else 0, int(m.sum())]
                for n, m in opts.items()
            }
    return [fit[-1], rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    routes = archive("site_set")
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five products")
    data = {}
    for r in roots:
        info = routes[r.name][0]
        route = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[r.name] = run(r) if route == "stationary" else None
    with lzma.open("normal_parts_site_tip.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
