"""Evaluate multiscale compact object proposals after normal calibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .peak_set import Population
from .site_route import candidate
from .site_shell import fit, outline, proposals, refine, samples


def run(root, pop):
    sets = samples(load_normals(root / "train/good"), pop)
    print(root.name, pop, flush=True)
    nets = {str(s): fit(sets, s) for s in (42, 7)}
    limits = {}
    for im in load_normals(root / "validation/good"):
        for k, v, _, _ in proposals(im, pop, nets):
            limits[k] = max(limits.get(k, -float("inf")), v)
    print(limits, flush=True)
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        row = {}
        for k, v, center, radius in proposals(im, pop, nets):
            if v <= limits[k]:
                continue
            truth = (
                None
                if p.parent.name == "good"
                else load_mask(root, p.parent.name, p, im.shape[:2])
            )
            row[k] = [round(v, 4), center.tolist(), round(radius, 3)]
            options = [
                outline(im.shape[:2], center, radius, inner)
                for inner in (0, 0.4, 0.55, 0.7)
            ]
            for mask in [*options, refine(im, center, radius)]:
                row[k].append(
                    [0 if truth is None else int((truth & mask).sum()), int(mask.sum())]
                )
        if row:
            print(
                p.parent.name,
                p.stem,
                [(k, v[0], v[2], v[7]) for k, v in row.items()],
                flush=True,
            )
        rows[p.parent.name + "/" + p.stem] = row
    return {"limits": limits, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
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
        data[root.name] = (
            run(
                root,
                Population(
                    *(info[k] for k in ("radius", "count", "cutoff", "separation"))
                ),
            )
            if route == "mobile"
            else None
        )
    with lzma.open("normal_parts_site_shell.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
