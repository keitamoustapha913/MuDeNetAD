"""Refit the diameter model and compare every proposed outline to archived counts."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_diameter import Diameter
from .shared_diameter_report import data
from .shared_patchwork_check import measure

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    result = measure(Path(sys.argv[1]), seed, Diameter)
    if "--verify" in sys.argv:
        _, p, rows = data(seed)
        if (p, seed, rows) != result:
            raise ValueError("Diameter candidate mismatch")
        print(seed, len(rows))
    else:
        print(json.dumps(result, separators=(",", ":")))
