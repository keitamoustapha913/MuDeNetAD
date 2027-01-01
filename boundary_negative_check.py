"""Evaluate learned trimming decisions with both target categories withheld."""

import argparse
import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import examples, proposals, train
from boundary_affinity_check import summarize
from boundary_negatives import negatives
from boundary_transfer import split
from boundary_utility import decide, describe, fit, trials
from completion_check import inspect_archive


def review(net, models, image, prior):
    trim = proposals(net, image, prior, methods=("trim95",))["trim95"]
    result = {"trim95": trim}
    evidence = describe(image, prior, trim) if not np.array_equal(prior, trim) else None
    for name, model in models.items():
        score = decide(model, evidence) if evidence is not None else 0
        result[name] = trim if score > 0.9 else prior
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    targets = []
    for path in args.archives:
        with lzma.open(path, "rb") as stream:
            targets.append(json.loads(stream.readline())[0])
    sources = split(args.roots, targets)
    model = train(examples(sources, args.seed), args.seed)
    simulated = list(trials(sources, model, args.seed))
    extra = list(negatives(sources, model, args.seed))
    groups = [
        [(x, y) for thin, x, y in extra if thin == value] for value in (False, True)
    ]
    n = min(map(len, groups))
    if n == 0:
        raise ValueError("No matching negative examples")
    decision = {
        "cautious": fit(simulated, args.seed),
        "ellipse": fit(simulated + groups[0][:n], args.seed),
        "stroke": fit(simulated + groups[1][:n], args.seed),
        "all_strokes": fit(simulated + groups[1], args.seed),
    }
    counts = [
        len(simulated),
        sum(d > 0 for _, d in simulated),
        sum(d < 0 for _, d in simulated),
    ]
    counts.extend(map(len, groups))
    print(counts, file=sys.stderr, flush=True)
    ref = {
        (s, p, a): r
        for s, p, a, _, r, _ in map(
            json.loads, Path("boundary_utility_results.txt").read_text().splitlines()
        )
    }
    for path in args.archives:
        data = inspect_archive(
            path, args.roots, lambda im, m, _: review(model, decision, im, m)
        )
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        result = summarize(data, lines, methods=("prior", "trim95", *decision))
        old = ref[args.seed, data[0], data[1]]
        if (
            result[-1]["trim95"] != old["trim95"]
            or result[-1]["cautious"] != old["cautious"]
            or result[-1]["prior"] != old["prior"]
        ):
            raise ValueError("Different input or fit")
        print(
            json.dumps([args.seed, *result, counts], allow_nan=False),
            flush=True,
        )
