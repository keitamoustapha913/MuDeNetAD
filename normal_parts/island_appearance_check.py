"""Evaluate normal component discovery, including products where it abstains."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .island_appearance import IslandAppearance, discover


def run(root, seed, *, detail=False):
    from .island_detail import IslandDetail

    train = load_normals(root / "train/good")
    layout = discover(train)
    if layout is None:
        return {"layout": None}
    model = (IslandDetail if detail else IslandAppearance).learn(
        train, load_normals(root / "validation/good"), seed
    )
    if model is None:
        return {"layout": list(layout), "rejected": True}
    return {"layout": list(layout), **evaluate_detector(root, model)}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    detail = "--detail" in sys.argv
    for path in sys.argv[3 if detail else 2 :]:
        root = Path(path)
        for seed in (42, 7):
            data = run(root, seed, detail=detail)
            print(root.name, seed, data["layout"], data.get("limits"), flush=True)
            with lzma.open(out / f"{root.name}-{seed}.json.xz", "wt") as stream:
                json.dump(data, stream, separators=(",", ":"), allow_nan=False)
