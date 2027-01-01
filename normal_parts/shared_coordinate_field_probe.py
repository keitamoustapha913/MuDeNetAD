"""Move measurements instead of image pixels, avoiding artificial boundary cues."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_coordinate_field import Field
from .shared_texture_consistency import describe


def pairs(shape, step, rng, count=256):
    h, w = shape
    y = rng.integers(0, h - step, count)
    x = rng.integers(0, w - step, count)
    vertical = rng.integers(0, 2, count)
    # Allow either endpoint to be anywhere in the perpendicular direction.
    x = np.where(vertical, rng.integers(0, w, count), x)
    y = np.where(vertical, y, rng.integers(0, h, count))
    return (y, x), (y + step * vertical, x + step * (1 - vertical))


def compare(model, features, a, b):
    # The same two observations contribute to both totals. Only location changes.
    z = (features - model.center) / model.scale
    first, second = z[a], z[b]
    for key, (mu, var) in model.refs.items():

        def cost(i, j, mu=mu, var=var):
            return (
                (i - np.broadcast_to(mu, z.shape)[j]) ** 2
                / np.broadcast_to(var, z.shape)[j]
            ).mean(-1)

        normal = cost(first, a) + cost(second, b)
        swapped = cost(first, b) + cost(second, a)
        yield key, (swapped > normal).sum(), (swapped == normal).sum(), len(normal)


def variable_pairs(model, a, b):
    # Use only training variation to select the harder half of the grid.
    variation = model.refs["local"][1].mean(-1)
    high = variation > np.median(variation)
    keep = high[a] & high[b]
    return tuple(axis[keep] for axis in a), tuple(axis[keep] for axis in b)


def run(root, variable=False):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    model = Field((describe(read(p)) for p in train), (42, 7))
    rng = np.random.default_rng(42)
    counts = {}
    for path in valid:
        x = describe(read(path))
        for step in (1, 8, 32):
            a, b = pairs(x.shape[:2], step, rng)
            if variable:
                a, b = variable_pairs(model, a, b)
            for key, win, tie, n in compare(model, x, a, b):
                counts.setdefault((key, step), np.zeros(3, np.int64))
                counts[key, step] += [win, tie, n]
    for (key, step), (win, tie, n) in counts.items():
        yield f"{root.name} {key} {step} {win} {tie} {n} {100 * (win + 0.5 * tie) / n:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    variable = paths[:1] == ["--variable"]
    if variable:
        paths.pop(0)
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    for root in roots:
        for line in run(root, variable):
            lines.append(line)
            print(line, flush=True)
    file = Path(
        "shared_coordinate_field_variable.txt"
        if variable
        else "shared_coordinate_field_probe.txt"
    )
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Probe mismatch")
