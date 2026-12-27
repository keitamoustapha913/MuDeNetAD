"""Archive score and mask controls for the order of context calibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .context_calibration import CalibratedPair
from .data import load_normals, read


def measure(root, model):
    record = {"images": {}, "scores": {}, "limits": model.limits}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for p in sorted((root / "test" / group).glob("*.png")):
            im = read(p)
            masks, scores = model.evaluate(im)
            truth = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            key = group + "/" + p.stem
            record["images"][key] = [
                int(truth.sum()),
                {k: [int((v & truth).sum()), int(v.sum())] for k, v in masks.items()},
            ]
            record["scores"][key] = scores
    return record


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    for arg in sys.argv[2:]:
        root = Path(arg)
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for offset in (1000, 0):
            model = CalibratedPair(
                train, val, tuple(offset + s for s in (42, 7, 13, 31))
            )
            rec = measure(root, model)
            print(
                root.name,
                offset,
                rec["limits"],
                [k for k, (t, v) in rec["images"].items() if v][:12],
                flush=True,
            )
            with lzma.open(folder / f"{root.name}_{offset}.xz", "wt") as f:
                json.dump(rec, f, allow_nan=False)
        del train, val
