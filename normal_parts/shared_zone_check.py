"""Refit the same location prediction task for each supplied healthy collection."""

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patchwork_check import measure
from .shared_zone import Grid, Zone

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    for folder in args.folders:
        data = measure(folder, args.seed, Grid if args.grid else Zone)
        print(json.dumps(data, separators=(",", ":")), flush=True)
        print(args.seed, data[0], len(data[-1]), file=sys.stderr, flush=True)
