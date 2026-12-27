import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_template import calibrate, learn, proposal


def run(r):
    train, val = [load_normals(r / g / "good") for g in ("train", "validation")]
    data = {}
    for s in (42, 7):
        fit = learn(train, val, s)
        if fit is None:
            return None
        limits = calibrate(fit, val)
        print(s, [p[3] for p in fit[1]], limits, flush=True)
        if limits is None:
            return None
        rows = {}
        for p in sorted(r.glob("test/*/*.png")):
            im = read(p)
            v = proposal(fit, limits, im)
            key = p.parent.name + "/" + p.stem
            rows[key] = None
            if v is None:
                continue
            scores, masks = v
            truth = (
                load_mask(r, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            opts = [
                [0 if truth is None else int((m & truth).sum()), int(m.sum())]
                for m in masks
            ]
            rows[key] = [scores, *opts]
        data[str(s)] = [float(fit[0].depth * min(fit[0].heights)), rows]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    routes = archive("bridge")["42"]
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five collections")
    data = {r.name: run(r) if routes[r.name] else None for r in roots}
    with lzma.open("normal_parts_site_template.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
