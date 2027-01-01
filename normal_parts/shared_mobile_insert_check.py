"""Measure the synthetic insertion control on every test photograph."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_mobile_insert import Added
from .shared_patchwork_check import measure

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    result = measure(Path(sys.argv[1]), seed, Added)
    print(json.dumps(result, separators=(",", ":")))
