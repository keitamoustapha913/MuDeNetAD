"""Ask whether an existing warning lies on a larger region of unusual material."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .outline_extension import extend
from .patch_balance_results import read
from .patch_density import PatchDensity
from .warning_cache import score, verified_masks


def corrections(prior, proposals):
    for name in ("1_0", "3_0", "7_0", "7_0.5"):
        if name not in proposals:
            continue
        extra = proposals[name]
        common = (prior & extra).sum()
        if not common:
            continue
        grown = extend(prior, extra, extra)
        yield name, grown
        if common * 2 >= prior.sum():
            yield name + "_majority", grown
        if extra.sum() > prior.sum():
            yield name + "_larger", grown


def run(root, cache, seed):
    data = read(Path("normal_parts_trim_live.json.xz"))[seed]
    ref = read(Path("normal_parts_patch_density.json.xz"))[seed]
    model = PatchDensity.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        int(seed),
    )
    if model.limits != ref["limits"]:
        raise ValueError("Changed density calibration")
    rows = {}
    for key, image, prior, truth in verified_masks(root, cache, seed, data):
        rows[key] = {}
        expected = ref["images"][key][1]
        if not expected or not prior.any():
            continue
        proposals = model.masks(image)
        if {
            k: score(m, truth)[1:] for k, m in proposals.items() if m.any()
        } != expected:
            raise ValueError(f"Different prediction on {key}")
        rows[key] = {name: score(m, truth) for name, m in corrections(prior, proposals)}
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    with lzma.open(sys.argv[4], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
