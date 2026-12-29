"""Compare radial cut evidence with and without angular contrast on empty masks."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .site_radial_cut import RadialCut
from .site_relief_check import replay


def compare(roots):
    return replay(roots, RadialCut, "site_relief_counts.csv", ("smooth", "selected"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    compare(parser.parse_args().roots)
