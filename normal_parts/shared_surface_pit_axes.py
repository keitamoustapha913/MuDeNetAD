"""Compare the mark decisions before restricting them to blank prior masks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_experts import groups
from .shared_surface_pit import direction, locate, patch_at, samples, scores
from .shared_surface_shading import collect, parts_for


def measure(crop):
    return samples(patch_at(crop, locate(crop)))


def compare(root, seed):
    paths = sorted(root.glob("train/good/*.png"))
    images = np.stack([read(p) for p in paths[:96]])
    valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
    parts = parts_for(images, valid, seed)
    if not parts:
        return
    train = collect(images, parts)
    held = collect(valid, parts)
    rules = {}
    for role, crops in train.items():
        if role not in held:
            continue
        rows = [measure(c) for c in crops + held[role]]
        learned = direction([row[0] for row in rows[: len(crops)]])
        axes = {
            "intensity": np.ones(3),
            "fixed": np.array([0.0, -1.0, 1.0]),
            "learned": learned,
        }
        rules[role] = {
            name: (axis, np.max([scores(row, axis) for row in rows], 0))
            for name, axis in axes.items()
        }
    for label, files in [
        ("reserved", paths[96:]),
        ("test", sorted(root.glob("test/*/*.png"))),
    ]:
        results = {name: [] for name in ("intensity", "fixed", "learned")}
        for path in files:
            alarms = set()
            for role, crops in groups(read(path), parts):
                for *_, crop in crops:
                    row = measure(crop)
                    for name, (axis, limits) in rules.get(role, {}).items():
                        if (scores(row, axis) > limits).all():
                            alarms.add(name)
            for name in alarms:
                results[name].append(path.relative_to(root).as_posix())
        for name, hits in results.items():
            yield f"{root.name} {seed} {label} {name} {len(hits)}" + "".join(
                f" {key}" for key in hits
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for seed in (42, 7):
            for line in compare(root, seed):
                print(line, flush=True)
