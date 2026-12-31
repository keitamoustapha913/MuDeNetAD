"""Measure path interruptions with and without learned extent correction."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import path_palette as paths
from .logical_scan_check import count
from .path_gap import Gap


def measure(root, seed):
    data = paths.normal_data(root)
    if data is None:
        return None
    _, images, _, tracks = data
    width = float(np.median([p[2] for p in tracks["train"]]))
    net = paths.student.train(images["train"], tracks["train"], seed)
    gap = Gap.fit(data, net, width, seed)
    if gap is None:
        return None
    result = {"raw": {}, "learned": {}, "pad": gap.pad, "floor": gap.floor}
    for group in paths.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = paths.read(path)
            for mode, proposal in gap.candidates(im).items():
                truth = (
                    np.zeros_like(proposal)
                    if group == "good"
                    else load_mask(root, group, path, proposal.shape)
                )
                result[mode][group + "/" + path.stem] = count(proposal, truth)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, args.seed) for r in args.roots}, separators=(",", ":")
        )
    )
