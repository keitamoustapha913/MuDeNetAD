"""Keep weights and grid fixed while changing where averaging occurs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .conserved import inputs, learn
from .conserved_check import evaluate
from .data import read


def pool(x):
    return x.reshape(len(x), 32, 2, 32, 2, -1).mean((2, 4)).flatten(1, 2)


@torch.no_grad()
def encode(model, bank, late):
    net, mu, sd = model

    def project(x):
        return net((x - mu) / sd)

    return torch.cat(
        [pool(project(x)) if late else project(pool(x)) for x in bank.split(8)]
    ).numpy()


def load(paths):
    return torch.stack([inputs(read(p), 64) for p in paths])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    banks = []
    for root in roots:
        train = load(sorted((root / "train/good").glob("*.png")))
        val = load(sorted((root / "validation/good").glob("*.png")))
        paths = sorted((root / "test").glob("*/*.png"))
        banks.append((train, val, load(paths), paths))
        print(root.name, len(train), flush=True)
    records = {}
    for seed in (42, 7):
        model = learn([bank[0] for bank in banks], seed)
        for late in (False, True):
            key = str(seed) + ("_late" if late else "_early")
            records[key] = {}
            for root, bank in zip(roots, banks, strict=True):
                record = evaluate(
                    model, bank, root, lambda m, x, late=late: encode(m, x, late)
                )
                records[key][root.name] = record
                print(key, root.name, record["ratios"]["learned"][:2], flush=True)
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)
