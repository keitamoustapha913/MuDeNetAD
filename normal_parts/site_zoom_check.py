"""Audit neural scale proposals and final selector outputs on healthy images."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .peak_set import choose
from .site_route import discover_route, original_route
from .site_spacing_check import same
from .site_zoom import bank, propose


def key(pop):
    return None if pop is None else (pop.radius, pop.count)


def resize(images, factor):
    if factor == 1:
        return images
    return [
        cv.resize(
            im,
            None,
            fx=factor,
            fy=factor,
            interpolation=cv.INTER_AREA if factor < 1 else cv.INTER_LINEAR,
        )
        for im in images
    ]


def check(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    before = original_route(train, val)
    live = discover_route(train, val)
    if not same(before, live):
        raise ValueError((root.name, before[:2], live[:2]))
    print(root.name, live[0], flush=True)
    for f in (1, 0.8, 1.25, 0.9, 1.1):
        rows = bank(resize(train[::6], f))
        old = choose(rows[:, ::2])
        previous = key(old) if old.separation > 1 else None
        seeds = (42, 7, 13, 31)
        picks = [key(propose(rows, s)) for s in seeds]
        plain = [key(propose(rows, s, margin=False)) for s in seeds]
        partial = [key(propose(rows, s, complete=False)) for s in seeds]
        isolated = [key(propose(rows, s, neighbors=False)) for s in seeds]
        print(root.name, f, previous, plain, partial, isolated, picks, flush=True)
        if f == 1:
            expected = key(before[1]) if before[0] != "spatial" else None
            if picks != [expected] * len(seeds):
                raise ValueError("Unstable native proposal")
        elif f in (0.8, 1.25) and picks[0] is not None:
            result = discover_route(resize(train, f), resize(val, f))
            print(root.name, f, result[0], key(result[1]), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        check(Path(p))
