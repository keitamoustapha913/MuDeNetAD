"""Refit only the selected model and compare live edits with the archived ablation."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from boundary_strip import expand, learn
from boundary_strip_report import guarded, prior, read
from completion_check import inspect_archive


def verify(seed, roots):
    initial = prior()
    expected = guarded(initial, read(seed, initial))
    net = learn(roots[:3], seed, False)

    def review(im, mask, refs):
        return {"guarded": expand(net, im, mask)}

    for i, root in enumerate(roots):
        p, s, rows = inspect_archive(
            Path(f".artifacts/five/completion-42-{i}.xz"), roots, review
        )
        if p != root.name or s != 42:
            raise ValueError("Invalid archive")
        actual = initial[p] | {k: v["guarded"] for k, v in rows.items()}
        if actual != expected[p]:
            raise ValueError((p, [k for k in actual if actual[k] != expected[p][k]]))
        print(seed, p, len(actual), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(int(sys.argv[1]), list(map(Path, sys.argv[2:])))
