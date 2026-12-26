import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .edge_band import snap, votes
from .strip_progress import comparison
from .warning_cache import score, verified_masks


def run(root, cache):
    data = {}
    for s, old in comparison(Path("."))[0].items():
        rows = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": old}):
            if not m.any():
                continue
            rows[k] = {}
            x, y, w, h = cv.boundingRect(np.uint8(m))
            roi = np.s_[max(y - 40, 0) : y + h + 40, max(x - 40, 0) : x + w + 40]
            for width in (2, 4, 7, 10):
                p = snap(im, m, width)
                if np.array_equal(p, m):
                    continue
                v = votes(im[roi], m[roi], width)
                for q in (0.0, 0.333, 0.6):
                    a = m.copy()
                    a[roi] |= p[roi] & (v > q)
                    b = m.copy()
                    b[roi] &= p[roi] | (v >= -q)
                    rows[k][f"{width}_{q}"] = [score(a, t), score(b, t)]
        data[s] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(data, f, allow_nan=False)
