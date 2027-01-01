"""Measure what neural compression adds over direct splits of appearance histories."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from masked_excess import NAMES, Segment, maps
from masked_inventory_check import check
from masked_partition import cohesion, learned, split


def direct(data, seed):
    x = data.flatten(1, 2).transpose(0, 1).contiguous()
    x = (x - x.mean((0, 1))) / x.std((0, 1)).clamp_min(0.01)
    return split(x.flatten(1), torch.arange(len(x)))


def evaluate(root, mode, seed):
    values = []

    def record(data, seed):
        order = {"direct": direct, "learned": learned}[mode](data, seed)
        values.append(cohesion(order))
        return order

    result = check(
        root, seed, names=NAMES, measure=maps, segment=Segment, partition=record
    )
    return [mode, values[0], result]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[3:]):
        print(
            json.dumps(evaluate(root, sys.argv[1], int(sys.argv[2])), allow_nan=False),
            flush=True,
        )
