"""Measure candidate selection on unseen synthetic cuts and cavities."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_mark_profile import Profile, decisions, row
from .shared_surface_pit import direction, locate, scores
from .shared_surface_shading import collect, parts_for
from .shared_surface_shapes import cavity, slit


def challenge(root, seed):
    paths = sorted(root.glob("train/good/*.png"))
    images = np.stack([read(p) for p in paths[:96]])
    valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
    parts = parts_for(images, valid, seed)
    if not parts:
        return
    train = collect(images, parts)
    held = collect(valid, parts)
    extra = collect((read(p) for p in paths[96:]), parts)
    for role, crops in train.items():
        if role not in held or role not in extra:
            continue
        records = [row(im) for im in crops + held[role]]
        axis = direction([record[0] for record in records[: len(crops)]])
        limits = np.max([scores(record, axis) for record in records], 0)
        model = Profile.learn(crops, held[role], axis, seed)
        if model is None or not np.all(limits > 0):
            continue
        for simulate in (slit, cavity):
            rng = np.random.default_rng(128)
            count = np.zeros(5, int)
            for image in extra[role]:
                changed, truth = simulate(image, rng)
                if truth[locate(changed)]:
                    old, neural, contrast = decisions(row(changed), axis, limits, model)
                    count += [
                        1,
                        old,
                        old or neural,
                        old or contrast,
                        old or (neural and contrast),
                    ]
            yield (
                f"{root.name} {seed} {role} {simulate.__name__} items {len(extra[role])} located prior network contrast joint "
                + " ".join(map(str, count))
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for seed in (42, 7):
            for line in challenge(root, seed):
                print(line, flush=True)
