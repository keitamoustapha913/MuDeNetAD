"""Measure four independently fitted segmenters and all three-start majorities."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from .line_progress import comparison
from .substance_results import read, summarize
from .warning_cache import unpack, verified_masks

STARTS = ("42", "7", "13", "31")


def histogram(masks, truth):
    # Each bit records one detector's decision. Count both true and false pixels.
    if len(masks) != 4 or any(m.shape != truth.shape or m.dtype != bool for m in masks):
        raise ValueError("Need four matched binary predictions")
    code = sum(np.uint8(m) << i for i, m in enumerate(masks))
    return (
        np.bincount((code + 16 * np.uint8(truth)).ravel(), minlength=32)
        .reshape(2, 16)
        .tolist()
    )


def collect(root, main, extra, base):
    data = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(extra / f"{s}.bin.xz", "rb"))
            for s in STARTS[2:]
        ]
        readers = [
            verified_masks(root, main, s, {"images": base[s]}) for s in STARTS[:2]
        ]
        for (k, _, a, t), (j, _, b, other) in zip(*readers, strict=True):
            if k != j or not np.array_equal(t, other):
                raise ValueError("Unpaired images")
            masks = [a, b] + [
                unpack(f.read((a.size + 7) // 8), a.shape) for f in streams
            ]
            data[k] = histogram(masks, t)
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    return data


def counts(hist, subset, minimum):
    if not 1 <= minimum <= len(subset) or len(set(subset)) != len(subset):
        raise ValueError("Invalid vote")
    bits = sum(1 << STARTS.index(s) for s in subset)
    yes = np.array([(code & bits).bit_count() >= minimum for code in range(16)])
    return [int(hist[1].sum()), int(hist[1, yes].sum()), int(hist[:, yes].sum())]


def evaluate(data, base):
    if not data.keys() == base["42"].keys() == base["7"].keys():
        raise ValueError("Unpaired predictions")
    modes = {s: ((s,), 1) for s in STARTS}
    modes.update({"+".join(group): (group, 2) for group in combinations(STARTS, 3)})
    modes.update({f"{n}/4": (STARTS, n) for n in range(1, 5)})
    results = {name: {} for name in modes}
    for k, item in data.items():
        hist = np.asarray(item)
        if hist.shape != (2, 16) or hist.dtype.kind != "i" or np.any(hist < 0):
            raise ValueError("Invalid joint pixel counts")
        for name, (group, n) in modes.items():
            results[name][k] = counts(hist, group, n)
        if any(results[s][k] != base[s][k] for s in STARTS[:2]):
            raise ValueError("Prior counts changed")
    return results


if __name__ == "__main__":
    base = comparison(Path("."))[0]
    if len(sys.argv) == 4:
        data = collect(*map(Path, sys.argv[1:]), base)
        with lzma.open("normal_parts_start_votes.json.xz", "xt") as f:
            json.dump(data, f)
    else:
        data = read(Path("normal_parts_start_votes.json.xz"))
    for name, rows in evaluate(data, base).items():
        print(name, json.dumps(summarize(rows)))
