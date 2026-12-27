"""Measure large warning replacements. Only the evaluator reads defect masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import read
from .quiet_patch import fit, propose, texture


def measure(root, seed, areas):
    samples = [texture(read(p)) for p in sorted(root.glob("train/good/*.png"))[::4]]
    state = fit(samples, int(seed))
    cal = [
        propose(read(p), state)[0] for p in sorted(root.glob("validation/good/*.png"))
    ]
    records = {}
    for key, area in areas.items():
        if area < 10000:
            continue
        path = root / "test" / (key + ".png")
        a, m = propose(read(path), state)
        truth = (
            load_mask(root, path.parent.name, path, m.shape)
            if path.parent.name != "good"
            else m & False
        )
        records[key] = [*a, int(truth.sum()), int((m & truth).sum()), int(m.sum())]
    return [cal, records]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    root, source, output = map(Path, sys.argv[1:])
    for s, rows in json.loads(source.read_text()).items():
        result = measure(root, s, {k: v[2] for k, v in rows[root.name].items()})
        (output / f"{root.name}_{s}.json").write_text(json.dumps(result))
