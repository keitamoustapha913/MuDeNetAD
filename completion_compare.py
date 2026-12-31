"""Measure both fits and the healthy response controls on actual prior masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from completion_audit import compare
from completion_check import evaluate
from completion_net import examples, train
from completion_reference import references


def summarize(data):
    product, seed, updates = data
    lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    results = compare(data, lines, extra=("median", "maximum", "paired"))
    for choices in updates.values():
        for k, j in (("maximum", "median"), ("median", "half")):
            if any(a > b for a, b in zip(choices[k], choices[j])):
                raise ValueError("Non-nested counts")
    return [
        product,
        seed,
        len(updates),
        {
            k: [
                {
                    g: [round(m["pooled"], 5), round(m["mean"], 5)]
                    for g, m in metrics.items()
                },
                effects,
            ]
            for k, (metrics, effects) in results.items()
        },
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    patches = examples(args.roots, "train", args.seed, 64)
    net = train(patches, args.seed)
    paired = train(patches, args.seed, healthy_pairs=True)
    for path in args.archives:
        data = evaluate(
            net, path, args.roots, reference_loader=references, paired_net=paired
        )
        if data[1] != args.seed:
            raise ValueError("Mismatch between training and inspection seeds")
        print(json.dumps(summarize(data), allow_nan=False), flush=True)
