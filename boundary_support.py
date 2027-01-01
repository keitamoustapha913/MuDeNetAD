"""Measure whether a narrow band leaves enough interior evidence to trim."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import band, examples, proposals, train
from boundary_affinity_check import summarize
from boundary_transfer import split
from completion_check import inspect_archive


def supported(prior, edge):
    count, labels, stats, _ = cv.connectedComponentsWithStats(prior.astype("B"))
    interior = np.bincount(labels[prior & ~edge], minlength=count)
    total = stats[:, cv.CC_STAT_AREA]
    return (interior > 0)[labels], (2 * interior > total)[labels]


def review(net, image, prior):
    if not prior.any():
        return dict.fromkeys(("trim95", "core", "majority", "whole"), prior)
    edge = band(prior)
    proposal = proposals(net, image, prior, methods=("trim95",))["trim95"]
    core, majority = supported(prior, edge)
    return {
        "trim95": proposal,
        "core": proposal | (prior & ~core),
        "majority": proposal | (prior & ~majority),
        "whole": proposal if 2 * (prior & ~edge).sum() > prior.sum() else prior,
    }


def stratify(data, lines):
    product, _, updates = data
    rows = {}
    for line in lines:
        p, key, n, _, _, h, a = line.split()
        if p != product or not key.startswith("structural_anomalies/"):
            continue
        n, h, a = map(int, (n, h, a))
        if a == 0:
            continue
        _, hit, size = updates.get(key, {}).get("trim95", [n, h, a])
        rows[key] = (a, 200 * hit / (n + size) - 200 * h / (n + a))
    ordered = sorted(rows.values())
    result = []
    for group in np.array_split(np.asarray(ordered), 3):
        d = group[:, 1]
        result.append(
            [
                len(group),
                int(group[:, 0].min()),
                int(group[:, 0].max()),
                int((d < 0).sum()),
                int((d > 0).sum()),
                round(float(d.mean()), 5),
            ]
        )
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
    ref = {
        (s, p, a): r
        for s, _, _, p, a, _, r in map(
            json.loads, Path("boundary_transfer_results.txt").read_text().splitlines()
        )
    }
    for path in args.archives:
        data = inspect_archive(path, args.roots, lambda im, m, _: review(model, im, m))
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        result = summarize(
            data, lines, methods=("prior", "trim95", "core", "majority", "whole")
        )
        old = ref[args.seed, data[0], data[1]]
        if result[-1]["trim95"] != old["three"] or result[-1]["prior"] != old["prior"]:
            raise ValueError("Different input or fit")
        print(
            json.dumps([args.seed, *result, stratify(data, lines)], allow_nan=False),
            flush=True,
        )
