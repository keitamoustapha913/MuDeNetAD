"""Refit the scatter model and compare every proposed outline to archived counts."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patchwork_check import measure
from .shared_scatter import Scatter
from .shared_scatter_report import data

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    result = measure(Path(sys.argv[1]), seed, Scatter)
    if "--verify" in sys.argv:
        _, p, rows = data(seed)
        if (p, seed, rows) != result:
            raise ValueError("Scatter candidate mismatch")
        print(seed, len(rows))
    else:
        print(json.dumps(result, separators=(",", ":")))
