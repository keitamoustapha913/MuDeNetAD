"""Measure contour novelty independently of the earlier image decisions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .closed_edges import EdgeMemory
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def check(root):
    def normals(split):
        return (read(p) for p in sorted((root / split / "good").glob("*.png")))

    model = EdgeMemory.learn(normals("train"), normals("validation"))
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = model.proposals(im) if model else {}
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                {k: count(m, truth)[1:] for k, m in masks.items()},
            ]
    return {"limits": model.limits.tolist() if model else [], "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    print(
        json.dumps(
            check(parser.parse_args().root), allow_nan=False, separators=(",", ":")
        )
    )
