"""Measure sensitivity to model choice and the validation maximum."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import item_indent as indent


def peaks(scores):
    return np.array([indent.items.dep.injury.strongest(row)[0] for row in scores])


def summary(train, validation, good):
    a, b, c = map(peaks, (train, validation, good))
    if len(b) < 2 or not all(np.isfinite(v).all() for v in (a, b, c)):
        raise ValueError("Need finite responses and at least two validation photos")
    second, limit = np.sort(b)[-2:]
    return {
        "limit": float(limit),
        "highest_test": float(c.max()),
        "train_above": int((a > limit).sum()),
        "healthy_above": int((c > limit).sum()),
        "second": float(second),
        "healthy_above_second": int((c > second).sum()),
    }


def audit(rows):
    for i, name in enumerate((*indent.SEEDS, "average")):
        yield name, summary(*(r[i] if i < len(r) else np.mean(r, axis=0) for r in rows))


def check(root):
    for cell, params, nets, _ in indent.learn(root):
        groups = []
        for split in ("train", "validation", "test"):
            bank, _ = indent.items.crops(
                indent.load_normals(root / split / "good"), cell, params
            )
            groups.append([indent.items.dep.fields(n, bank, params[0]) for n in nets])
        for name, result in audit(groups):
            print(root.name, name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        check(root)
