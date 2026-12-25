"""Replay a learned edge fallback on previously empty predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .evidence_context_results import verify
from .logical_scan_results import summarize
from .patch_origin import PatchOrigin
from .region_lines import RegionLines


def evaluate(root, seed, rows):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    origin = PatchOrigin.learn(train, val, seed)
    model = RegionLines.learn(origin, train, val)
    updated = {key: rows.copy() for key in ("global", "single", "bundle", "color")}
    changes = {key: {} for key in updated}
    for key, (t, _, p) in rows.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        proposals = model.masks(im)
        if not any(mask.any() for mask in proposals.values()):
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        if truth.sum() != t:
            raise ValueError(key)
        for name, mask in proposals.items():
            if mask.any():
                changes[name][key] = updated[name][key] = [
                    t,
                    int((truth & mask).sum()),
                    int(mask.sum()),
                ]
    return {
        "limits": model.limits.tolist(),
        "changes": changes,
        "reports": {k: summarize(v) for k, v in updated.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    prior = verify(
        json.loads(Path("normal_parts_evidence_context_results.json").read_text()),
        Path("."),
    )[args.root.name]
    print(
        json.dumps(
            {s: evaluate(args.root, int(s), rows) for s, rows in prior.items()},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
