"""Withhold the last two collections when fitting the outline network."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity_check import summarize
from boundary_window import edit, examples, fit
from completion_check import inspect_archive


def run(roots, seed, mixed, rotations=False):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    net = fit(*examples(roots[:3], seed, mixed), seed)

    def review(im, mask, refs):
        return edit(net, im, mask, rotations=rotations)

    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    for i, root in enumerate(roots):
        data = inspect_archive(
            Path(f".artifacts/five/completion-42-{i}.xz"), roots, review
        )
        if data[:2] != [root.name, 42]:
            raise ValueError("Wrong archive order")
        yield [
            seed,
            mixed,
            *summarize(data, lines, methods=("prior", "trim", "add", "both")),
        ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("mixed", type=int, choices=(0, 1))
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    for row in run(args.roots, args.seed, bool(args.mixed), args.rotate):
        print(json.dumps(row, allow_nan=False), flush=True)
