"""Test shared response maps on the five products with fixed normal calibration."""

import argparse
import json
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .dense_paste import DensePaste, crops
from .dense_paste_check import images
from .outline_pairs import paste
from .role_vacancy_check import GROUPS
from .spatial_response import SpatialResponse


def check(root, model):
    detector = SpatialResponse.learn(
        model,
        (im for _, im in islice(images(root, "train/good"), 64)),
        (im for _, im in images(root, "validation/good")),
    )

    def record(im, truth):
        masks = detector.proposals(im)
        return [
            int(truth.sum()),
            {
                k: [int((mask & truth).sum()), int(mask.sum()), peak]
                for k, (peak, mask) in masks.items()
            },
        ]

    real = {}
    stress = {}
    rng = np.random.default_rng(167)
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            if group == "good":
                truth = np.zeros(im.shape[:2], bool)
                example = paste(im, rng)
                if example is not None:
                    stress[path.stem] = record(*example)
            else:
                truth = load_mask(root, group, path, im.shape[:2])
            real[group + "/" + path.stem] = record(im, truth)
    return {
        "limits": detector.limits,
        "stress": stress,
        "images": real,
        "validation": detector.validation,
    }


def run(roots, seed, checkpoint=None, random_weights=False):
    if random_weights:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = DensePaste().to(memory_format=torch.channels_last).eval()
    elif checkpoint:
        model = DensePaste().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        model.eval()
    else:
        sets = [crops(im for _, im in images(r, "train/good")) for r in roots]
        model = DensePaste.fit(sets, seed)
    return {r.name: check(r, model) for r in roots}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--random-weights", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.roots, args.seed, args.checkpoint, args.random_weights),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
