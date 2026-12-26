"""Refit the correction and verify cached warnings and normal insert controls."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .edge_progress import comparison
from .opening_scan import discover
from .radial_profile import axes, confidence, correct, learn, measure
from .radial_results import replay
from .space_control import probes
from .substance_results import read
from .warning_cache import score, verified_masks


def center_check(model, val):
    rng = np.random.default_rng(101)
    scores = []
    for i, c, area, _, _ in discover(val) or []:
        gray = cv.cvtColor(val[i], cv.COLOR_BGR2GRAY)
        r = np.sqrt(area / np.pi)
        shifted = c + axes()[rng.integers(128)] * rng.uniform(0.5, 2) * r
        scores.append(
            [confidence(model, measure(gray, point, r)) > 0.5 for point in (c, shifted)]
        )
    return len(scores), np.sum(scores, axis=0).tolist()


def run(root, cache):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    data = read(Path("normal_parts_radial_check.json.xz"))
    inventory = json.loads(
        Path("normal_parts_shared_composition_results.json").read_text()
    )
    for s, rows in comparison(Path("."))[0].items():
        model = learn(train, int(s))
        counted = 0
        erased = 0
        changed = 0
        for _clean, edited, warning, opening in probes(val):
            counted += int(opening.sum())
            result = correct(model, edited, warning)
            changed += int(np.any(result != warning))
            erased += int((opening & ~result).sum())
        print(s, counted, erased, changed, center_check(model, val), flush=True)
        expected = replay(rows, data[s], s, 0.6, 40, 2)
        keys = set()
        for k, im, m, t in verified_masks(root, cache, s, {"images": rows}):
            if inventory[s]["screw_bag"]["images"][k][2]:
                result = m
            else:
                result = correct(model, im, m)
            if score(result, t) != expected[k]:
                raise ValueError(f"Different integrated counts on {s}/{k}")
            keys.add(k)
        print(s, len(keys), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
