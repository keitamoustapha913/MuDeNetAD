"""Refit only collections and photos eligible for a shortage correction."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .motif_presence import Presence
from .patch_search import PatchSearch

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, aug = sys.argv[1:4]
    roots = {Path(p).name: Path(p) for p in sys.argv[4:]}
    with lzma.open("normal_parts_object_partition.xz", "rt") as f:
        control = json.load(f)[seed]
    records = {}
    for name, r in control.items():
        if r is None:
            continue
        root = roots[name]
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        search = PatchSearch.learn(train)
        print(name, search.count, flush=True)
        model = Presence(search, train, val, int(seed), bool(int(aug)))
        print(seed, aug, model.spare, model.weak, flush=True)
        images = {}
        low = min(search.locate(im)[-2, 2] for im in val)
        if low != r["report"]["low"]:
            raise ValueError("Different search calibration")
        for k, (t, opts) in r["images"].items():
            if "short" not in opts:
                continue
            path = root / "test" / (k + ".png")
            im = read(path)
            if search.locate(im)[-2, 2] >= low:
                raise ValueError("Expected a shortage")
            score, masks = model.inspect(im)
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else im[:, :, 0] < 0
            )
            if int(truth.sum()) != t:
                raise ValueError("Truth changed")
            images[k] = [
                score,
                {
                    key: [int((v & truth).sum()), int(v.sum())]
                    for key, v in masks.items()
                },
            ]
            print(k, round(score, 2), images[k][1], flush=True)
        records[name] = {"images": images, "limits": [model.spare, model.weak]}
    with lzma.open(Path(folder) / f"{seed}_{aug}.xz", "wt") as f:
        json.dump(records, f, allow_nan=False)
