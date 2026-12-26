"""Refine repeated detail after a four-fit vote, using no inventory override."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals
from .outline_pool import crop
from .paired_detail import bank, complete
from .start_votes import STARTS, comparison, evaluate, read, summarize
from .warning_cache import score, unpack, verified_masks


def adjust(normal, image, mask):
    return mask if crop(mask) is None else complete(image, mask, normal)


def run(root, main, extra):
    normal = bank(load_normals(root / "train/good"))
    base = comparison(Path("."))[0]
    rows = evaluate(read(Path("normal_parts_start_votes.json.xz")), base)
    changes = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(extra / f"{s}.bin.xz", "rb"))
            for s in STARTS[2:]
        ]
        readers = [
            verified_masks(root, main, s, {"images": base[s]}) for s in STARTS[:2]
        ]
        for (k, image, a, t), (j, _, b, other) in zip(*readers, strict=True):
            if k != j or not np.array_equal(t, other):
                raise ValueError("Unpaired images")
            masks = [a, b] + [
                unpack(f.read((a.size + 7) // 8), a.shape) for f in streams
            ]
            votes = np.sum(masks, axis=0)
            for minimum in (2, 3):
                name = f"{minimum}/4"
                before = votes >= minimum
                if score(before, t) != rows[name][k]:
                    raise ValueError("Different vote counts")
                after = adjust(normal, image, before)
                if not np.array_equal(before, after):
                    changes.setdefault(name, {})[k] = score(after, t)
                    print(name, k, rows[name][k], score(after, t), flush=True)
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    for name in ("2/4", "3/4"):
        print(name, summarize(rows[name] | changes.get(name, {})))
    return changes


if __name__ == "__main__":
    cv.setNumThreads(1)
    changes = run(*map(Path, sys.argv[1:]))
    with open("normal_parts_voted_detail.json", "x") as f:
        json.dump(changes, f, allow_nan=False)
