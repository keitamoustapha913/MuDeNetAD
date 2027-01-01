import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_core import bank, search
from context_zoom import prepare, proposal
from context_zoom_check import evaluate
from context_zoom_fit import choose
from context_zoom_match import match, templates
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root, seed):
    data = prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    valid = load_normals(root / "validation/good")
    model, history = choose(data, valid, seed, relight=True)
    limit, changes = evaluate(root, valid, lambda image: proposal(model, image))
    full = templates(data)
    core = bank(data)
    evidence = {}
    for k in changes:
        image = read(root / "test" / (k + ".png"))
        _, mask = proposal(model, image)
        entry = []
        for fn, patterns in ((match, full), (search, core)):
            v, candidate = fn(patterns, image)
            entry.append([v, score(mask, candidate)])
        evidence[k] = entry
    return history, limit, changes, evidence


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2])),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
