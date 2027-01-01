"""Compare equal-size random and hard negative draws from healthy products."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from relation_mining import mine, refine
from texture_candidates_check import evaluate
from texture_relation import candidates, samples, train
from tile_reliability_check import empty


def compare(roots, fits, reader, setup):
    reference = {
        p: data
        for p, *data in map(
            json.loads, Path("texture_relation_results.txt").read_text().splitlines()
        )
    }
    eligible = empty()
    for root in roots:
        p, limits, alarms, hits = evaluate(root, eligible, setup(root), reader)
        lim, alerts, original = reference[p]
        for s in fits:
            k = f"both_{s}"
            if (
                limits[k] != lim[k]
                or alerts[k] != alarms[k]
                or any(hits[key].get(k) != original[key].get(k) for key in hits)
            ):
                raise ValueError("Original model changed")
        print(json.dumps([p, limits, alarms, hits], allow_nan=False), flush=True)


def fine_tune(roots):
    rows = samples(roots, 42)
    fits = {s: train(rows, s) for s in (42, 7)}
    extra = mine(roots, fits, 43)
    variants = {}
    for s, (center, scale, models) in fits.items():
        updated = {"both": models["both"]}
        for name, draw in zip(("random", "hard"), extra[s], strict=True):
            updated[name] = (slice(None), refine(fits[s], rows, draw, s))
        variants[s] = (center, scale, updated)
    return variants


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len(roots) != 5 or len({r.resolve() for r in roots}) != 5:
        raise ValueError("Expected five collections")
    variants = fine_tune(roots)
    compare(roots, variants, candidates, lambda root: variants)
