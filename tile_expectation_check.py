"""Compare normal color prediction, held-out errors and real localization."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from fine_context import render, tiles
from fine_ranking import ranking, summarize
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from tile_expectation import Expectation, select


def check(root, seed, *, ablation=False):
    def load(paths):
        return np.stack([tiles(read(p)) for p in paths])

    train = load(sorted((root / "train/good").glob("*.png")))
    valid = load(sorted((root / "validation/good").glob("*.png")))
    model = Expectation.fit(train, seed)
    fields, errors = zip(*model.maps(valid, ablation=ablation), strict=True)
    limits = {}
    for name in fields[0]:
        a = np.stack([f[name] for f in fields])
        limits[name] = [float(a.max()), float(np.quantile(a, 0.995))]
    mse = {k: float(np.mean([e[k] for e in errors])) for k in errors[0]}
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = {name: {} for name in limits}
    diagnostic = {name: [] for name in limits}
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        for path, (fields, _) in zip(
            batch, model.maps(load(batch), ablation=ablation), strict=True
        ):
            group = path.parent.name
            key = group + "/" + path.stem
            masks = {k: select(f, *limits[k]) for k, f in fields.items()}
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for name, mask in masks.items():
                if ablation and group == "structural_anomalies":
                    diagnostic[name].append(ranking(fields[name], truth))
                rows[name][key] = (
                    count(render(mask, shape), truth)
                    if mask.any()
                    else [int(truth.sum()), 0, 0]
                )
    results = {}
    for name, r in rows.items():
        results[name] = {
            g: score(r, g)
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        }
        results[name]["alerts"] = {k: v for k, v in r.items() if v[2]}
    out = {"limits": limits, "mse": mse, "results": results}
    if ablation:
        out["ranking"] = {
            name: summarize(values) for name, values in diagnostic.items()
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        print(
            json.dumps(
                [root.name, check(root, args.seed, ablation=args.ablation)],
                allow_nan=False,
            ),
            flush=True,
        )
