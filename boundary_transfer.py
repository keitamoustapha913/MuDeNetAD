"""Fit boundary classifiers without target examples and check fixed inspection masks."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import examples, proposals, train
from boundary_affinity_check import summarize
from completion_check import inspect_archive


def split(roots, targets):
    if (
        len(roots) != 5
        or len({r.resolve() for r in roots}) != 5
        or len({r.name for r in roots}) != 5
    ):
        raise ValueError("Expected five distinct collections")
    if (
        len(targets) != 2
        or len(set(targets)) != 2
        or not set(targets) <= {r.name for r in roots}
    ):
        raise ValueError("Expected two distinct known targets")
    return [r for r in roots if r.name not in targets]


def merge(*groups):
    return tuple(np.concatenate(arrays) for arrays in zip(*groups, strict=True))


def review(models, im, mask):
    choices = {}
    for name, model in models.items():
        out = proposals(model, im, mask, methods=("trim95",))["trim95"]
        if (out & ~mask).any():
            raise ValueError("Expected removal only")
        choices[name] = out
    return choices


def check(roots, archives, seed):
    targets = []
    for archive in archives:
        with lzma.open(archive, "rb") as stream:
            targets.append(json.loads(stream.readline())[0])
    sources = split(roots, targets)
    # Generate the three-source set before opening either target training folder.
    source = examples(sources, seed)
    shared = train(source, seed)
    extra = {
        name: examples([next(r for r in roots if r.name == name)], seed + i + 1)
        for i, name in enumerate(targets)
    }
    full = train(merge(source, *extra.values()), seed)
    for i, (name, archive) in enumerate(zip(targets, archives, strict=True)):
        other = targets[1 - i]
        models = {
            "three": shared,
            "four": train(merge(source, extra[other]), seed),
            "five": full,
        }

        def predict(image, mask, _, nets=models):
            return review(nets, image, mask)

        data = inspect_archive(archive, roots, predict)
        if data[0] != name:
            raise ValueError("Target changed")
        lines = Path(f"paired_fresh_{data[1]}.txt").read_text().splitlines()
        yield [
            seed,
            [r.name for r in sources],
            other,
            *summarize(data, lines, methods=("prior", *models)),
        ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    for result in check(args.roots, args.archives, args.seed):
        print(json.dumps(result, allow_nan=False), flush=True)
