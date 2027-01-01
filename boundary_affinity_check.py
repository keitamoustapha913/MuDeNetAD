"""Measure bidirectional local edits on every verified photograph."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, proposals, train
from completion_check import inspect_archive
from normal_parts.live_evaluate import report


def summarize(
    data, lines, *, methods=("prior", "add", "trim", "both", "confident", "strict")
):
    product, seed, updates = data
    tables = {k: {} for k in methods}
    effects = {k: {} for k in methods}
    for line in lines:
        p, key, n, _, _, h, a = line.split()
        if p != product:
            continue
        base = list(map(int, (n, h, a)))
        if key in tables["prior"]:
            raise ValueError("Duplicate reference")
        if key in updates and (not base[2] or set(updates[key]) != set(methods[1:])):
            raise ValueError("Unexpected update")
        for m in methods:
            row = updates.get(key, {}).get(m, base)
            if row[0] != base[0] or bool(row[2]) != bool(base[2]):
                raise ValueError("Changed annotation or alarm")
            tables[m][key] = row
            delta = row[1] * (base[0] + base[2]) - base[1] * (row[0] + row[2])
            if delta:
                group = key.split("/")[0]
                effects[m].setdefault(group, [0, 0])[int(delta > 0)] += 1
    if not set(updates) <= set(tables["prior"]):
        raise ValueError("Unpaired cases")
    results = {}
    for m, table in tables.items():
        scores = report({product: table})["all"]
        results[m] = [
            {
                group: [round(g["pooled"], 5), round(g["mean"], 5), g["overlap"]]
                for group, g in scores.items()
            },
            effects[m],
        ]
    return [product, seed, len(updates), results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--removal", action="store_true")
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    net = train(examples(args.roots, args.seed), args.seed)
    variants = (
        ("trim", "trim80", "trim95", "trim99")
        if args.removal
        else ("add", "trim", "both", "confident", "strict")
    )
    for path in args.archives:
        data = inspect_archive(
            path, args.roots, lambda im, m, _: proposals(net, im, m, methods=variants)
        )
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        print(
            json.dumps(
                [args.seed, *summarize(data, lines, methods=("prior", *variants))],
                allow_nan=False,
            ),
            flush=True,
        )
