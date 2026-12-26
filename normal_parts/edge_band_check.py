import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .edge_band import snap
from .strip_progress import comparison
from .warning_cache import score, verified_masks


def run(root, cache):
    data = {}
    for s, old in comparison(Path("."))[0].items():
        rows = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": old}):
            if m.any():
                rows[k] = {}
                for width in (2, 4, 7, 10):
                    p = snap(im, m, width)
                    rows[k][str(width)] = [score(p, t), score(p & m, t)]
        data[s] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(data, f, allow_nan=False)
