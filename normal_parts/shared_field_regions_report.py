"""Partition missed defects by stage and compare region calibration rules."""

import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .shared_field_cache import load
from .shared_field_regions import Decision, diagnose, resize
from .shared_texture_consistency_report import add, summary


def evaluate(root, folder):
    valid, maps, paths, shapes = load(root, folder)
    archived = Path("shared_coordinate_field_results.txt").read_text().splitlines()
    for i, seed in enumerate([42, 7]):
        prefix = f"{root.name} net{seed}"
        model = Decision(valid[:, i])
        rows = {}
        counts = {}
        for path, m, shape in zip(paths, maps[:, i], shapes, strict=True):
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            predictions = {}
            for method, labels, mask, score, (limit, relaxed) in model.candidates(m):
                best = resize(mask, truth.shape)
                predictions[method] = best if score > limit else np.zeros_like(best)
                predictions[method + "_95"] = (
                    best if score > relaxed else np.zeros_like(best)
                )
                if group != "good":
                    stage = diagnose(labels, best, score > limit, truth)
                    counts.setdefault((method, group), Counter())[stage] += 1
            base = predictions["raw_sum"]
            for key in ["relative_sum", "relative_balanced"]:
                predictions["fallback_" + key] = (
                    base if base.any() else predictions[key]
                )
            add(rows, group, truth, predictions)
        lines = list(summary(prefix, rows))
        if lines[0].replace(" raw_sum ", " ") not in archived:
            raise ValueError(f"Original benchmark changed: {lines[0]}")
        yield from lines
        for (method, group), c in counts.items():
            yield f"{prefix} stages {method} {group} " + " ".join(
                str(c[k]) for k in ("absent", "outranked", "rejected", "hit")
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    mode, folder, *paths = sys.argv[1:]
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    for root in roots:
        for line in evaluate(root, Path(folder)):
            print(line, flush=True)
            lines.append(line)
    file = Path("shared_field_regions_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
