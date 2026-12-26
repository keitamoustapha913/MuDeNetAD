"""Fit normal foreground roles and evaluate surplus proposals on every product."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .island_surplus import IslandSurplus

if __name__ == "__main__":
    cv.setNumThreads(1)
    out = Path(sys.argv[1])
    for name in sys.argv[2:]:
        root = Path(name)
        model = IslandSurplus.learn(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )
        data = (
            {"layout": None}
            if model is None
            else {"layout": list(model.layout), **evaluate_detector(root, model)}
        )
        print(root.name, data["layout"], data.get("limits"), flush=True)
        (out / f"{root.name}.json.xz").write_bytes(
            lzma.compress(
                json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
            )
        )
