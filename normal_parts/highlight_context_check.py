"""Compare the learned surface prior with the archived reflection cutoff."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .highlight_context import ContextCheck
from .luster_results import RESULT
from .substance_results import read as archive


def measure(root, model, previous):
    if model.limits != previous["limits"]:
        raise ValueError("Calibration changed")
    record = {"images": {}, "scores": {}}
    for key, (t, options) in previous["images"].items():
        proposals = {}
        if "average" in options:
            p = root / "test" / (key + ".png")
            im = read(p)
            masks = model.masks(im)
            group = p.parent.name
            truth = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            if int(truth.sum()) != t:
                raise ValueError("Truth mismatch")
            proposals = {
                k: [int((v & truth).sum()), int(v.sum())]
                for k, v in masks.items()
                if v.any()
            }
            record["scores"][key] = model.last
        record["images"][key] = [t, proposals]
    return record


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    records = archive(RESULT)
    for arg in (a for a in sys.argv[2:] if a != "--hard"):
        root = Path(arg)
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for seeds in [(42, 7), (13, 31)]:
            model = ContextCheck(train, val, seeds, hard="--hard" in sys.argv)
            key = f"{root.name}_{seeds[0]}"
            rec = measure(root, model, records[key])
            print(key, len(rec["scores"]), flush=True)
            with lzma.open(folder / f"{key}.xz", "wt") as f:
                json.dump(rec, f, allow_nan=False)
        del train, val
