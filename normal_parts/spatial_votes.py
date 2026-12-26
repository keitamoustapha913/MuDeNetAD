"""Resolve split votes from agreement in the surrounding region."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from .detail_progress import comparison
from .start_votes import STARTS, histogram
from .substance_results import read, summarize
from .warning_cache import score, unpack, verified_masks


def policies(masks):
    votes = np.sum(masks, axis=0)
    weak = votes >= 3
    strong = votes >= 4
    if not weak.any():
        yield "empty", weak
        return
    _, labels = cv.connectedComponents(np.uint8(weak))
    shared = np.bincount(labels[strong], minlength=labels.max() + 1)
    yield "connected", weak & (shared[labels] > 0) if strong.any() else weak
    for radius in (1, 2, 4, 8):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        near = cv.dilate(np.uint8(strong), kernel) > 0
        yield f"near{radius}", weak & near if strong.any() else weak
        local = cv.blur(np.float32(votes), (2 * radius + 1,) * 2)
        yield f"mean{radius}", strong | (weak & (local >= 3)) if strong.any() else weak
        counts = sum(cv.dilate(np.uint8(m), kernel) for m in masks)
        yield f"support{radius}", weak & (counts >= 4) if strong.any() else weak
        yield f"extend{radius}", weak | ((votes == 2) & near)
    # Choose the tied pixels according to the average signed distance to the six boundaries.
    for width in (2, 4, 8):
        distance = np.zeros_like(votes, dtype="f")
        for m in masks:
            for region, sign in ((m, 1), (~m, -1)):
                distance += sign * np.minimum(
                    width, cv.distanceTransform(np.uint8(region), cv.DIST_L2, 5)
                )
        yield (
            f"depth{width}",
            strong | (weak & (distance >= 0)) if strong.any() else weak,
        )


def run(root, main, extra):
    base = comparison(Path("."))[0]
    joint = read(Path("normal_parts_detail_votes.json.xz"))
    results = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(extra / f"{s}.bin.xz", "rb"))
            for s in (*STARTS[2:], "17", "23")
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
            if histogram(masks, t) != joint[k]:
                raise ValueError("Different vote counts")
            results[k] = {name: score(mask, t) for name, mask in policies(masks)}
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(*map(Path, sys.argv[1:]))
    with lzma.open("normal_parts_spatial_votes.json.xz", "xt") as f:
        json.dump(data, f)
    for name in sorted(set().union(*data.values()) - {"empty"}):
        r = summarize(
            {k: v[name] if name in v else v["empty"] for k, v in data.items()}
        )
        print(name, r["structural_anomalies"], r["logical_anomalies"]["dice"])
