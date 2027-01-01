"""Measure sensitivity to controlled substitutions in held-out healthy images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .conserved import encode, learn
from .conserved_check import load
from .shared_pairs import MODES, Alarm, Pairs
from .shared_totals import blocks, flatten


def substitute(bank, within):
    # Cycle through all 16 positions deterministically. Each image supplies one query.
    slots = blocks(bank)
    changed = slots.clone()
    i = torch.arange(len(bank))
    target = i % 16
    if within:
        other = (target + 1 + (i // 16) % 15) % 16
        changed[i, target] = slots[i, other]
        changed[i, other] = slots[i, target]
    else:
        changed[i, target] = slots[i.roll(1), target]
    return flatten(changed), target


def measure(model, valid, within):
    changed, idx = substitute(valid, within)
    baseline = model.fields(valid)
    rule = Alarm(baseline)
    fields = model.fields(changed)
    # Compare against the same target content in its original photograph.
    reference = baseline if within else baseline.roll(1, 0)

    def inner(x):
        z = blocks(x.flatten(2).transpose(1, 2))
        return (
            z[torch.arange(len(x)), idx]
            .reshape(len(x), 8, 8, -1)[:, 1:-1, 1:-1]
            .mean((1, 2))
        )

    effect = inner(fields) - inner(reference)
    result = {}
    for j, key in enumerate(MODES):
        if key == "shifted":
            continue
        alarm = fields[:, j].amax((1, 2)) > rule.high[j]
        loc = fields[:, j].flatten(1).argmax(1)
        owner = loc // 256 * 4 + (loc % 32) // 8
        delta = effect[:, j]
        result[key] = [
            int(alarm.sum()),
            int((alarm & (owner == idx)).sum()),
            float(delta.mean()),
            int((delta > 1e-6).sum()),
        ]
    return result


def run(roots, seed):
    source = [load(sorted((root / "train/good").glob("*.png"))) for root in roots[:3]]
    encoder = learn(source, seed)
    for i, root in enumerate(roots):
        x = source[i] if i < 3 else load(sorted((root / "train/good").glob("*.png")))
        model = Pairs(torch.from_numpy(encode(encoder, x)))
        valid = torch.from_numpy(
            encode(encoder, load(sorted((root / "validation/good").glob("*.png"))))
        )
        yield [
            root.name,
            seed,
            len(valid),
            measure(model, valid, True),
            measure(model, valid, False),
        ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
