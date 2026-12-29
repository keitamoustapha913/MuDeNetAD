"""Compare constant shadows, a lower threshold and learned weak edges."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .site_cut_extent import CutExtent
from .site_relief_check import replay


def compare(roots):
    return replay(
        roots,
        CutExtent,
        "site_relief_counts.csv",
        ("original", "low", "faded", "selected"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    compare(parser.parse_args().roots)
