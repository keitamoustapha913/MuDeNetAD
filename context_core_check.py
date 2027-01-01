import json
import sys
from pathlib import Path

import cv2 as cv

from context_core import bank, search
from context_edge import edges, search_edges
from context_zoom import prepare
from context_zoom_check import evaluate
from normal_parts.data import load_normals


def check(root, edge=False):
    data = prepare(load_normals(root / "train/good"))
    if data is None or not (patterns := bank(data)):
        return None
    valid = load_normals(root / "validation/good")
    if edge:
        gradients = edges(patterns)
        return evaluate(root, valid, lambda image: search_edges(gradients, image))
    return evaluate(root, valid, lambda image: search(patterns, image))


if __name__ == "__main__":
    cv.setNumThreads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), "--edge" in sys.argv),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
