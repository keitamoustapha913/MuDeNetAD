"""Evaluate the strongest region even when it fails healthy calibration."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from localization_metrics import load_mask
from material_likelihood import Rule, features, field, fit, strongest
from normal_parts.data import read
from normal_parts.warning_cache import score


def bank_for(root):
    paths = sorted((root / "train/good").glob("*.png"))
    rng = np.random.default_rng(42)
    rows = []
    for i in rng.permutation(len(paths))[:96]:
        view = features(read(paths[i], 320)).reshape(-1, 20)
        rows.append(view[rng.integers(len(view), size=1024)])
    return torch.cat(rows)


def run(root, seed):
    bank = bank_for(root)
    nets = [fit(bank, seed, mode) for mode in (False, True)]
    held = [
        features(read(p, 320)) for p in sorted((root / "validation/good").glob("*.png"))
    ]
    rules = [Rule(np.stack([field(net, v) for v in held])) for net in nets]
    keys = eligible(root.name)
    details = {}
    healthy = []
    for key in keys:
        path = root / "test" / (key + ".png")
        view = features(read(path, 320))
        shape = read(path).shape[:2]
        options = [
            strongest(field(net, view), rule.level, shape)
            for net, rule in zip(nets, rules, strict=True)
        ]
        if path.parent.name == "good":
            healthy.append([v for v, _ in options])
        else:
            truth = load_mask(root, path.parent.name, path, shape)
            details[key] = [[v, score(m, truth)] for v, m in options]
    return [
        root.name,
        seed,
        len(keys),
        [[r.level, r.limit] for r in rules],
        healthy,
        details,
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), allow_nan=False), flush=True
        )
