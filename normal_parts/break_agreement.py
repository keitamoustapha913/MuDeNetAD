"""Ask two differently trained surface models to confirm additions to a warning."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .discontinuity import SurfaceNet
from .local_break import LocalBreak
from .outline_extension import extend
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def additions(prior, a, b):
    common = a & b
    return {
        "common": extend(prior, a, b),
        "joined": extend(prior, a | b, a | b) if (prior & common).any() else prior,
        "pair": prior | common,
    }


def restore(folder, seed, report):
    model = SurfaceNet()
    model.load_state_dict(torch.load(folder / f"{seed}.pt", weights_only=True))
    detector = LocalBreak(model.eval(), 0.625)
    detector.limits = report["limits"]
    return detector


def run(root, cache, first, second):
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))
    reports = [
        read(Path(f"normal_parts_local_break_{mode}.json.xz"))
        for mode in ("mixed", "erase")
    ]
    out = {}
    for seed, record in base.items():
        models = [
            restore(folder, seed, report[seed])
            for folder, report in zip((first, second), reports, strict=True)
        ]
        rows = out[seed] = {}
        for key, image, mask, truth in verified_masks(root, cache, seed, record):
            rows[key] = {}
            # Preselect with recorded presence only. Refit masks must reproduce counts.
            options = [d[seed]["images"][key][1] for d in reports]
            modes = set(options[0]) & set(options[1])
            if not modes or not mask.any():
                continue
            fields = [m.masks(image) for m in models]
            for mode in sorted(modes):
                if not mode.endswith("_1"):
                    continue
                a, b = (d[mode] for d in fields)
                if [score(m, truth)[1:] for m in (a, b)] != [d[mode] for d in options]:
                    raise ValueError(f"Different proposal on {seed}/{key}")
                rows[key][mode] = {
                    name: score(v, truth) for name, v in additions(mask, a, b).items()
                }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(*map(Path, sys.argv[1:5]))
    with lzma.open(sys.argv[5], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
