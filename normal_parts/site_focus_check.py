"""Evaluate agreement between a local texture classifier and dominant colors."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .discovery import appearance_modes
from .extent_mass_results import read
from .link_check import collect
from .site_focus import (
    compare,
    evidence,
    familiarity,
    learn,
    local,
    location,
    score,
    select,
)
from .site_hide import describe, detail, split


def run(root, prior, energy, sliding):
    train, query, n, paths, _shape = collect(root, describe)
    labels = appearance_modes(train)
    counts = np.bincount(labels).tolist()
    if counts != prior["counts"]:
        raise ValueError("Different appearance groups")
    print(root.name, counts, flush=True)
    if len(counts) < 2:
        return None
    means, _var, strong, hidden = split(train, labels)
    x = detail(train, hidden)
    if energy:
        center = location(x, labels, hidden)
    else:
        chosen = select(x, labels)
        center = chosen[1] if chosen else None
    if center is None:
        return None
    keys = [p.parent.name + "/" + p.stem for p in paths]
    if keys != prior["keys"] or n != prior["n"]:
        raise ValueError("Different photos")
    scores = {}
    for seed in (42, 7):
        if sliding:
            net = learn(local(train, center), labels, seed)
            values = score(net, local(query, center), means, strong, query)
            values = np.column_stack(
                [
                    values,
                    evidence(net, local(train, center), labels, local(query, center)),
                    familiarity(query, means, strong),
                ]
            )
        else:
            values = compare(train, query, labels, center, hidden, means, strong, seed)
        print(
            center,
            seed,
            values[:n, 2].sum(),
            [k for k, v in zip(keys, values[n:]) if v[2]][:36],
            flush=True,
        )
        scores[str(seed)] = values.tolist()
    return {"center": list(map(int, center)), "keys": keys, "n": n, "scores": scores}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--energy", action="store_true")
    group.add_argument("--sliding", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    roots = sorted(args.roots, key=lambda r: r.name)
    prior = read("site_hide")
    if [r.name for r in roots] != sorted(prior):
        raise ValueError("Supply five collections")
    data = {r.name: run(r, prior[r.name], args.energy, args.sliding) for r in roots}
    name = "site_focus" if args.energy else "site_focus_cv"
    if args.sliding:
        name = "site_focus_sliding"
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
