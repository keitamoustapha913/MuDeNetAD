"""Evaluate learned trimming decisions with both target categories withheld."""

import argparse
import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, train
from boundary_affinity_check import summarize
from boundary_transfer import split
from boundary_utility import fit, review, trials
from completion_check import inspect_archive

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
    decision = fit(simulated, args.seed)
    counts = [
        len(simulated),
        sum(d > 0 for _, d in simulated),
        sum(d < 0 for _, d in simulated),
    ]
    print(counts, file=sys.stderr, flush=True)
    ref = {
        (s, p, a): r
        for s, _, _, p, a, _, r in map(
            json.loads, Path("boundary_transfer_results.txt").read_text().splitlines()
        )
    }
    for path in args.archives:
        data = inspect_archive(
            path, args.roots, lambda im, m, _: review(model, decision, im, m)
        )
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        result = summarize(
            data, lines, methods=("prior", "trim95", "utility", "cautious")
        )
        old = ref[args.seed, data[0], data[1]]
        if result[-1]["trim95"] != old["three"] or result[-1]["prior"] != old["prior"]:
            raise ValueError("Different input or fit")
        print(
            json.dumps([args.seed, *result, counts], allow_nan=False),
            flush=True,
        )
