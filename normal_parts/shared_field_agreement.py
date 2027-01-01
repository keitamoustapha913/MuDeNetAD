"""Measure whether overlapping evidence can protect against extra false alarms."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .shared_field_channels import choose, combine
from .shared_field_channels_cache import NAMES
from .shared_field_regions import resize
from .shared_texture_consistency_report import add, summary


def agreement(masks):
    base = masks["mean"]
    first = masks["spatial"]
    second = masks["unplaced"]
    controls = combine(masks)
    common = first & second
    vote = common | (masks["peak"] & (first | second))
    return {
        "mean": base,
        "paired": controls["paired"],
        "both_warn": choose(base, first if second.any() else common),
        "overlap": choose(base, common),
        "union": choose(base, (first | second) if common.any() else common),
        "vote": choose(base, vote),
    }


def stability(left, right):
    if left.keys() != right.keys():
        raise ValueError("Method mismatch")
    for method, group in left.items():
        pairs = list(zip(group, right[method], strict=True))
        if any(a[:2] != b[:2] for a, b in pairs):
            raise ValueError("Truth mismatch")
        for label in ("logical_anomalies", "structural_anomalies", "good"):
            index = 3 if label == "good" else 2
            flags = [(a[index] > 0, b[index] > 0) for a, b in pairs if a[0] == label]
            counts = [
                flags.count(state)
                for state in [
                    (True, True),
                    (True, False),
                    (False, True),
                    (False, False),
                ]
            ]
            yield f"stability {method} {label} " + " ".join(map(str, counts))


def run(root, folder):
    rows = {42: {}, 7: {}}
    with np.load(folder / f"{root.name}.npz") as cache:
        paths = sorted(root.glob("test/*/*.png"))
        expected = [
            (seed, str(path.relative_to(root))) for path in paths for seed in rows
        ]
        if list(zip(cache["seeds"], cache["paths"], strict=True)) != expected:
            raise ValueError("Unexpected photo order")
        for (seed, relative), shape, bits in zip(
            expected, cache["shapes"], cache["masks"], strict=True
        ):
            path = root / relative
            label = path.parent.name
            masks = dict(
                zip(NAMES, np.unpackbits(bits, axis=-1).astype(bool), strict=True)
            )
            predictions = {k: resize(v, shape) for k, v in agreement(masks).items()}
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(rows[seed], label, truth, predictions)
    archive = Path("shared_field_channels_results.txt").read_text().splitlines()
    for seed, group in rows.items():
        prefix = f"{root.name} net{seed}"
        lines = list(summary(prefix, group))
        if not all(line in archive for line in lines[:2]):
            raise ValueError("Previous results changed")
        yield from lines
    for row in stability(rows[42], rows[7]):
        yield f"{root.name} {row}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    mode, folder, *paths = sys.argv[1:]
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    for root in roots:
        for line in run(root, Path(folder)):
            print(line, flush=True)
            lines.append(line)
    file = Path("shared_field_agreement_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Agreement mismatch")
