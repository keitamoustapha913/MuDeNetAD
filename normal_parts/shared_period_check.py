"""Measure periodic texture proposals on every test photograph."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patchwork_check import measure
from .shared_period import Period

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    result = measure(Path(sys.argv[1]), seed, Period)
    print(json.dumps(result, separators=(",", ":")))
