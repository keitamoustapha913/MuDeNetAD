"""Measure prompted segmentation against the exact earlier mobile masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .discontinuity import SurfaceNet
from .outline_extension import segment
from .patch_balance_results import read as archive
from .warning_cache import score, verified_masks


def evaluate(root, folder):
    base = archive(Path("normal_parts_abundance_live.json.xz"))
    models = {}
    for s in ("42", "7", "13", "31"):
        net = SurfaceNet(4)
        net.load_state_dict(torch.load(folder / f"{s}.pt", weights_only=True))
        models[s] = net.eval()
    out = {}
    for seed, record in base.items():
        rows = out[seed] = {}
        for key, im, mask, truth in verified_masks(root, folder, seed, record):
            rows[key] = {}
            for s, net in models.items():
                p = segment(net, im, mask)
                if p is None:
                    continue
                rows[key][s] = {}
                for cutoff in (0.25, 0.5, 0.75):
                    result = p > cutoff
                    rows[key][s][str(cutoff)] = [
                        *score(result, truth)[1:],
                        int((result & mask).sum()),
                    ]
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    report = evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(report, stream, allow_nan=False)
