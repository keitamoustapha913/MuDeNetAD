"""Compare normal-calibrated changes of direction at recurring sites."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bend import examples, fit, geometry, proposals
from .site_route import candidate


def run(root, count, shorten, fine=False):
    train = load_normals(root / "train/good")
    model = geometry(train, count)
    print(model, flush=True)
    if model is None:
        return None
    sets = examples(train, model)
    nets = {str(s): fit(sets, s, shorten=shorten, fine=fine) for s in (42, 7)}
    limits = {}
    for im in load_normals(root / "validation/good"):
        for s, (score, _) in proposals(im, model, nets).items():
            limits[s] = max(limits.get(s, -float("inf")), score)
    print(limits, flush=True)
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.parent.name + "/" + p.stem
        rows[key] = {}
        for s, (score, field) in proposals(im, model, nets).items():
            truth = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else None
            )
            opts = []
            for cut in (0.3, 0.5, 0.65):
                mask = field > cut
                opts.append(
                    [0 if truth is None else int((mask & truth).sum()), int(mask.sum())]
                )
            rows[key][s] = [score, *opts]
        if any(s in limits and v[0] > limits[s] for s, v in rows[key].items()):
            print(key, [(round(v[0], 3), v[2]) for v in rows[key].values()], flush=True)
    return {"limits": limits, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    routes = archive("site_set")
    fine = "--fine" in sys.argv
    shorten = "--bend-only" not in sys.argv
    roots = [Path(v) for v in sys.argv[1:] if v not in ("--bend-only", "--fine")]
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five collections")
    data = {}
    for root in roots:
        info = routes[root.name][0]
        route = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[root.name] = (
            run(root, info["count"], shorten, fine) if route == "stationary" else None
        )
    name = "site_bend" if shorten else "site_bend_only"
    if fine:
        name += "_fine"
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
