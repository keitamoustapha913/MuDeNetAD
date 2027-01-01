import json
import sys
from pathlib import Path

import cv2 as cv

from context_zoom import prepare
from context_zoom_check import evaluate
from context_zoom_match import match, templates
from normal_parts.data import load_normals


def check(root):
    data = prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    bank = templates(data)
    valid = load_normals(root / "validation/good")
    return evaluate(root, valid, lambda im: match(bank, im))


if __name__ == "__main__":
    cv.setNumThreads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))
