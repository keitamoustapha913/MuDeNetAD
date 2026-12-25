"""Measure single-edge and paired-edge alarms before integration with inventory decisions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .mobile_profile import MobileProfile, candidates


@torch.no_grad()
def strongest(model, im):
    rows = candidates(im, model.box, model.detector)
    if not rows:
        return 0.0
    z = np.stack([r[0] for r in rows])
    return max(
        0.0, float(model.net(torch.from_numpy((z - model.mean) / model.std)).max())
    )


def probe(root, output):
    run = json.loads((output / "report.json").read_text())
    if run.get("inventory_method") != "mobile" or len(run["regions"]) != 1:
        raise ValueError("Expected one learned mobile region")
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    region = np.zeros(train.shape[1:3], "uint8")
    x, y, w, h = run["regions"][0]
    region[y : y + h, x : x + w] = 1
    model = MobileProfile.learn(region, train, validation, run["seed"])
    if model is None:
        raise ValueError("No stable profile model")
    single = max(strongest(model, im) for im in validation)
    result = {"single_limit": single, "pair_limit": model.limit}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        images = sorted((root / "test" / group).glob("*.png"))
        hits = {"single": [], "pair": []}
        for path in images:
            im = read(path)
            if strongest(model, im) > single:
                hits["single"].append(path.stem)
            if model.predict(im) is not None:
                hits["pair"].append(path.stem)
        result[group] = hits
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(args.root, args.output), indent=2, allow_nan=False))
