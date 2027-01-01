"""Compare local and exchanged calibration on two fixed targets."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, train
from boundary_affinity_check import summarize
from boundary_calibration import calibrate, review
from boundary_fading import pairs
from boundary_transfer import split
from boundary_utility import fit, trials
from completion_check import inspect_archive


def check(roots, archives, seed):
    targets = []
    for path in archives:
        with lzma.open(path, "rb") as stream:
            targets.append(json.loads(stream.readline())[0])
    sources = split(roots, targets)
    net = train(examples(sources, seed), seed)
    rows = list(trials(sources, net, seed))
    rows.extend((x, d) for kind, x, d in pairs(sources, net, seed) if kind == "faded")
    decision = fit(rows, seed)
    calibration = [
        calibrate(next(r for r in roots if r.name == name), net, decision, seed)
        for name in targets
    ]
    reference = {
        (s, p, a): r
        for s, p, a, _, r, _ in map(
            json.loads, Path("boundary_fading_results.txt").read_text().splitlines()
        )
    }
    for i, path in enumerate(archives):
        local, other = calibration[i], calibration[1 - i]
        levels = {
            "fixed": 0.9,
            "local95": local[1],
            "local_max": local[2],
            "other95": other[1],
            "other_max": other[2],
        }
        data = inspect_archive(
            path,
            roots,
            lambda image, mask, _, cuts=levels: review(
                net, decision, cuts, image, mask
            ),
        )
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        result = summarize(data, lines, methods=("prior", *levels))
        old = reference[seed, data[0], data[1]]
        if (
            result[-1]["fixed"] != old["all_faded"]
            or result[-1]["prior"] != old["prior"]
        ):
            raise ValueError("Different input or fit")
        yield [seed, *result, local, other]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    for row in check(args.roots, args.archives, args.seed):
        print(json.dumps(row, allow_nan=False), flush=True)
