"""Measure rotated patch matches against normal reference maxima."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .line_progress import comparison
from .paired_detail import planes, proposals, reference
from .warning_cache import read, score, verified_masks


def run(root, cache):
    groups = sorted((root / "train/good").glob("*.png"))
    normals = [planes(read(path)) for path in groups[::5]]
    inventory = json.loads(
        Path("normal_parts_shared_composition_results.json").read_text()
    )
    out = {}
    for s, rows in comparison(Path("."))[0].items():
        out[s] = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": rows}):
            if not m.any() or inventory[s]["screw_bag"]["images"][k][2]:
                continue
            out[s][k] = {}
            options = {name: (p, mask) for name, p, _, mask in proposals(im, m)}
            if "1_3" not in options:
                continue
            p, mask = options["1_3"]
            if not (mask & m).any():
                continue
            free = next(
                value for name, value, _, _ in proposals(im, m, 1.01) if name == "1_3"
            )
            refs = reference(im, m, normals)
            out[s][k] = {
                "match": p,
                "free": free,
                "refs": refs,
                "union": score(mask | m, t),
            }
            print(
                s,
                k,
                round(p / free, 3),
                [round(p - np.median(refs[i::3]), 4) for i in range(3)],
                flush=True,
            )
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as f:
        json.dump(data, f, allow_nan=False)
