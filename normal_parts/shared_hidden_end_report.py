"""Evaluate hidden member prediction after replaying the thick part baseline."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_hidden_end import Completion
from .shared_thick_parts_report import evaluate

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root, Completion):
            print(line, flush=True)
