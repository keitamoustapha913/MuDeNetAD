"""Check independent synthetic images and all previously verified proposals."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from extent_review import examples, fit, refine, segment
from local_outline import LocalOutline, outline
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from patch_context_audit import accept


def check(root, run):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    detector = LocalOutline(train, valid)
    candidates = accept(run["scores"]["42_1"], 0.95) & accept(
        run["scores"]["7_1"], 0.95
    )
    out = {}
    for seed in [42, 7]:
        net, n = fit(detector, train, seed)
        synthetic = []
        for features, target, mask, total in examples(detector, valid, 1001, 100):
            pred = segment(net, features)
            synthetic.append(
                [
                    int(200 * (target & m).sum()) / (total + int(m.sum()))
                    for m in [mask, pred]
                ]
            )
        rows = {}
        for key in sorted(candidates):
            path = root / "test" / (key + ".png")
            image = read(path)
            field = detector.field(image)
            mask = outline(field, detector.scale, detector.limit, image.shape[:2])
            if mask.sum() != run["areas"][key]:
                raise ValueError("Candidate area mismatch")
            pred = refine(net, image, field, mask)
            group = path.parent.name
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            rows[key] = count(pred, truth)
        out[seed] = {
            "training": n,
            "synthetic": len(synthetic),
            "mean": np.mean(synthetic, axis=0).tolist(),
            "rows": rows,
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    runs = dict(
        map(json.loads, Path("patch_context_results.txt").read_text().splitlines())
    )
    for root in map(Path, sys.argv[1:]):
        print(
            json.dumps([root.name, check(root, runs[root.name])], allow_nan=False),
            flush=True,
        )
