"""Compare verified alternatives with complete masks and prior measurements."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from completion_check import inspect_archive
from context_disagreement import alternatives
from normal_parts.data import load_normals
from patch_context import ContextReview
from patch_context_audit import accept


def check(archive, roots):
    with lzma.open(archive, "rb") as stream:
        product, seed, _ = json.loads(stream.readline())
    root = next(r for r in roots if r.name == product)
    review = ContextReview(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    data = inspect_archive(
        archive, roots, lambda im, m, _: alternatives(m, review.review(im, m))
    )
    scores = dict(
        map(json.loads, Path("patch_context_results.txt").read_text().splitlines())
    )[product]["scores"]
    verified = accept(scores["42_1"], 0.95) & accept(scores["7_1"], 0.95)
    fine = dict(
        map(json.loads, Path("local_outline_results.txt").read_text().splitlines())
    )[product]["rows"]
    lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    expected = {
        k: fine[k]
        for p, k, _, _, _, _, a in map(str.split, lines)
        if p == product and k in verified and 0 < int(a) < fine[k][2]
    }
    if {k: v["larger"] for k, v in data[2].items()} != expected:
        raise ValueError("Different context proposals")
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    for archive in map(Path, sys.argv[6:]):
        print(json.dumps(check(archive, roots), allow_nan=False), flush=True)
