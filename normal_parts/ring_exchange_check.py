"""Compare location alone with location and surrounding material on identical patches."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .ring_exchange import fields, proposals, train_models


def measure(root, seeds):
    models = train_models(load_normals(root / "train/good"), seeds)

    def maps(im):
        raw = fields(im, models)
        for width in (16, 24):
            a, b = [raw[width, s] for s in seeds]
            for mode, x in [
                ("first", a),
                ("second", b),
                ("mean", (a + b) / 2),
                ("min", a.clip(max=b)),
            ]:
                yield str(width) + mode, proposals(x, im.shape[:2])

    limits = {}
    for im in load_normals(root / "validation/good"):
        for name, (score, _) in maps(im):
            limits[name] = max(score, limits.get(name, 0))
    print(root.name, limits, flush=True)
    records = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        group = p.parent.name
        truth = load_mask(root, group, p, im.shape[:2]) if group != "good" else None
        opts = {}
        for name, (score, mask) in maps(im):
            if score > limits[name]:
                opts[name] = [
                    int((mask & truth).sum()) if truth is not None else 0,
                    int(mask.sum()),
                ]
        records[group + "/" + p.stem] = [
            int(truth.sum()) if truth is not None else 0,
            opts,
        ]
    return {"images": records, "limits": limits}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seeds = tuple(map(int, sys.argv[3:])) or (42, 7)
    result = measure(root, seeds)
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
    print(root.name, "finished", flush=True)
