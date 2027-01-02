"""Evaluate the same six combinations on every product without test-time routing."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patch_contour import compare
from .shared_patch_heads_report import maps, predictions
from .shared_tally_gate import ranking
from .shared_witness_audit import dataset, results


def report(root, data, seed, raw, edits, truth):
    _, v, _, actual, area, labels = data
    prefix = f"{root.name} net{seed}"
    values = {}
    for name, score, result in compare(raw, edits, truth, len(v), seed):
        values[name] = result
        print(
            prefix, name, "rank", *ranking(score, result[1], labels, actual), flush=True
        )
    lines = results(prefix, values, actual, area, labels)
    archive = Path("shared_patch_heads_results.txt").read_text().splitlines()
    for line in lines:
        if (
            " peak_fixed " in line
            and line.replace(" peak_fixed ", " stronger ") not in archive
        ):
            raise ValueError(f"Archived baseline changed: {line}")
    print(*lines, sep="\n", flush=True)


def evaluate(root, data):
    for seed, tests, _, net, held, truth in predictions(*data[:3], contour=True):
        report(root, data, seed, tests["stronger"], maps(net, held).amax(1), truth)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
