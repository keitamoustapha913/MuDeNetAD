"""Compare profile decisions and outlines with the earlier pit review."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_mark_profile import MODES, Review
from .shared_palette_refine_report import load_prior
from .shared_surface_pit_audit import audit
from .shared_surface_pit_report import run

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1] == "--audit":
        for root in map(Path, sys.argv[2:]):
            for seed in (42, 7):
                print(audit(root, seed, Review, MODES), flush=True)
    else:
        archive = load_prior("shared_palette_prior.txt.xz")
        for root in map(Path, sys.argv[1:]):
            for line in run(root, archive, review_type=Review):
                print(line, flush=True)
