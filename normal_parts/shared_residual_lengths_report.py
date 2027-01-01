"""Reproduce the two-length relation study."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_residual_lengths import Lengths
from .shared_residual_sets_report import run

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths)), Lengths):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_residual_lengths_results.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
