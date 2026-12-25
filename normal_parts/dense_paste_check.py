"""Compare identical synthetic edits with real unseen and clean photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .dense_paste import DenseDetector, DensePaste, crops, propose, restore
from .logical_scan_check import count
from .outline_pairs import paste
from .role_vacancy_check import GROUPS


def images(root, folder):
    for path in sorted((root / folder).glob("*.png")):
        yield path, read(path)


def check(root, model):
    limit = DenseDetector.calibrate(
        model, (im for _, im in images(root, "validation/good"))
    ).limit

    def record(im, truth):
        peak, mask = propose(model.field(im), im.shape[:2])
        return [*count(mask, truth), peak]

    real = {}
    stress = {}
    local = {}
    rng = np.random.default_rng(167)
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            if group == "good":
                truth = np.zeros(im.shape[:2], bool)
                example = paste(im, rng)
                if example is not None:
                    stress[path.stem] = record(*example)
                    local[path.stem] = record(restore(im, *example), example[1])
            else:
                truth = load_mask(root, group, path, im.shape[:2])
            real[group + "/" + path.stem] = record(im, truth)
    return {"limit": limit, "stress": stress, "local": local, "images": real}


def run(roots, seed, *, held=None, local=False):
    if len({r.name for r in roots}) != len(roots) or (
        held is not None and (len(roots) < 2 or held not in [r.name for r in roots])
    ):
        raise ValueError("Invalid training or held product")
    sets = [
        crops((im for _, im in images(r, "train/good")), local=local)
        for r in roots
        if r.name != held
    ]
    model = DensePaste.fit(sets, seed)
    return {r.name: check(r, model) for r in roots if held is None or r.name == held}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--held")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.roots, args.seed, held=args.held, local=args.local),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
