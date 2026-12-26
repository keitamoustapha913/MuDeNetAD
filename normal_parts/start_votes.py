"""Measure independently fitted segmenters and all three-start majorities."""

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
    if len(masks) not in (4, 6) or any(
        m.shape != truth.shape or m.dtype != bool for m in masks
    ):
        raise ValueError("Need four or six matched binary predictions")
    bins = 1 << len(masks)
    code = sum(np.uint8(m) << i for i, m in enumerate(masks))
    return (
        np.bincount((code + bins * np.uint8(truth)).ravel(), minlength=2 * bins)
        .reshape(2, bins)
        .tolist()
    )


def collect(root, main, extra, base, starts=STARTS):
    data = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(extra / f"{s}.bin.xz", "rb"))
            for s in starts[2:]
        ]
        readers = [
            verified_masks(root, main, s, {"images": base[s]}) for s in starts[:2]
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


def counts(hist, subset, minimum, starts=STARTS):
    if not 1 <= minimum <= len(subset) or len(set(subset)) != len(subset):
        raise ValueError("Invalid vote")
    bits = sum(1 << starts.index(s) for s in subset)
    yes = np.array(
        [(code & bits).bit_count() >= minimum for code in range(1 << len(starts))]
    )
    return [int(hist[1].sum()), int(hist[1, yes].sum()), int(hist[:, yes].sum())]


def evaluate(data, base, starts=STARTS):
    if not data.keys() == base["42"].keys() == base["7"].keys():
        raise ValueError("Unpaired predictions")
    modes = {s: ((s,), 1) for s in starts}
    modes.update({"+".join(group): (group, 2) for group in combinations(starts, 3)})
    modes.update({f"{n}/{len(starts)}": (starts, n) for n in range(1, len(starts) + 1)})
    results = {name: {} for name in modes}
    for k, item in data.items():
        hist = np.asarray(item)
        if (
            hist.shape != (2, 1 << len(starts))
            or hist.dtype.kind != "i"
            or np.any(hist < 0)
        ):
            raise ValueError("Invalid joint pixel counts")
        for name, (group, n) in modes.items():
            results[name][k] = counts(hist, group, n, starts)
        if any(results[s][k] != base[s][k] for s in starts[:2]):
            raise ValueError("Prior counts changed")
    return results


if __name__ == "__main__":
    starts = STARTS
    archive = "normal_parts_start_votes.json.xz"
    if "--detail" in sys.argv:
        from .detail_progress import comparison

        starts = (*STARTS, "17", "23")
        archive = "normal_parts_detail_votes.json.xz"
        sys.argv.remove("--detail")
    base = comparison(Path("."))[0]
    if len(sys.argv) == 4:
        data = collect(*map(Path, sys.argv[1:]), base, starts)
        with lzma.open(archive, "xt") as f:
            json.dump(data, f)
    else:
        data = read(Path(archive))
    for name, rows in evaluate(data, base, starts).items():
        print(name, json.dumps(summarize(rows)))
