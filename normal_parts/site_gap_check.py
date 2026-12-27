"""Measure validation-calibrated gaps using either learned or raw colors."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_gap import learn, score


def run(root, simple=False):
    train = load_normals(root / "train/good")
    models = {}
    for seed in (42, 7):
        model = learn(train, seed)
        if model is None:
            return None
        models[str(seed)] = model
    models["control"] = models["42"]
    records = {}
    val = load_normals(root / "validation/good")
    for key, model in models.items():
        limit = max(float(score(model, im, key == "control", simple)[0]) for im in val)
        records[key] = {"limit": limit, "photos": {}}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        for method, model in models.items():
            value, mask = score(model, im, method == "control", simple)
            record = records[method]
            record["photos"][key] = None
            if value > record["limit"]:
                hit = 0
                if path.parent.name != "good":
                    truth = load_mask(root, path.parent.name, path, mask.shape)
                    hit = int((mask & truth).sum())
                record["photos"][key] = [float(value), hit, int(mask.sum())]
    return records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--simple", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    roots = sorted(args.roots, key=lambda p: p.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply all five products")
    results = {}
    for root in roots:
        results[root.name] = run(root, args.simple)
        print(root.name, bool(results[root.name]), flush=True)
    name = "site_gap_simple" if args.simple else "site_gap"
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
