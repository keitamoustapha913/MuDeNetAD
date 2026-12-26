"""Check the material guard on known inserts and saved mobile predictions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .gloss_control import controls
from .gloss_guard import GuardedGloss
from .gloss_results import audit, compare, load_normals, read


def stress(model, val, seed):
    rng = np.random.default_rng(seed)
    rows = {}
    for width, im, mask in controls(val, seed):
        for noise in (0, 2):
            edited = im.copy()
            if noise:
                edited[mask] = np.clip(
                    edited[mask] + rng.normal(0, noise, (mask.sum(), 1)), 0, 255
                )
            lights = model.lights(edited)
            candidate = 2 * np.count_nonzero(mask & lights) > mask.sum()
            original = candidate and super(GuardedGloss, model).reject(edited, mask)
            final = original and model.guard.reject(edited, mask)
            row = rows.setdefault(f"{width}_{noise}", [0, 0, 0])
            row[0] += 1
            row[1] += int(original)
            row[2] += int(final)
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    branches = read(Path("normal_parts_branch_votes.json.xz"))
    path = Path(sys.argv[1])
    seed = int(sys.argv[2])
    previous = read(Path(f"normal_parts_spill_{seed}.json.xz"))
    if len(sys.argv) > 3:
        root, main, extra, second, dim = map(Path, sys.argv[3:])
        val = load_normals(root / "validation/good")
        model = GuardedGloss.learn(load_normals(root / "train/good"), val, seed)
        tests = {}
        for control in (13, 31, 71):
            tests[str(control)] = stress(model, val, control)
            print(seed, control, tests[str(control)], flush=True)
        edits = audit(
            model, root, [main, extra, second], dim, ref, branches, previous, seed
        )
        with lzma.open(path, "xt") as f:
            json.dump({"tests": tests, "edits": edits}, f)
    record = read(path)
    compare(ref, branches, previous, record["edits"])
