"""Refit normal-only mobile damage models and verify saved candidate records."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .motif_damage_check import MotifDamage, evaluate
from .shape_alarm_results import collect
from .site_unexplained_results import mobile, read

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if {r.name for r in roots} != mobile():
        raise ValueError("Supply the mobile collections")
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for seed in (42, 7):
            model = MotifDamage.learn(train, val, seed)
            for name, data in (
                ("motif_damage", evaluate(model, root)),
                ("site_rim", collect(root, seed)),
            ):
                if (
                    json.loads(json.dumps(data, allow_nan=False))
                    != read(name)[str(seed)][root.name]
                ):
                    raise ValueError(f"{name} mismatch at seed {seed}")
                print(root.name, seed, name, len(data["images"]), "records reproduced")
