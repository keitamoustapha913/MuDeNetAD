"""Score variant disagreement using each collection's normal photos."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .site_reliable import fit, predict
from .site_variant_check import run

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(
        sorted(map(Path, sys.argv[1:]), key=lambda r: r.name), fit, predict, minimum=0.2
    )
    with lzma.open("normal_parts_site_reliable.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
