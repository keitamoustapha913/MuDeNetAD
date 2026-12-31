"""Measure the best structural overlap possible inside the discovered regions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions
from .data import read


def coverage(masks, truth):
    area = int(truth.sum())
    if not area:
        raise ValueError("Empty structural annotation")
    best = max((int(np.count_nonzero(m & truth)) for m in masks), default=0)
    return [area, best]


def collect(root):
    paths = sorted((root / "train/good").glob("*.png"))
    images = np.stack([read(p) for i, p in enumerate(paths) if i % 5])
    masks = change_regions.stable(images) if min(images.shape[1:3]) >= 96 else []
    shape = images.shape[1:3]
    del images
    group = "structural_anomalies"
    counts = {
        p.stem: coverage(masks, load_mask(root, group, p, shape))
        for p in sorted((root / "test" / group).glob("*.png"))
    }
    return {"areas": [int(m.sum()) for m in masks], "images": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r) for r in parser.parse_args().roots},
            separators=(",", ":"),
        )
    )
