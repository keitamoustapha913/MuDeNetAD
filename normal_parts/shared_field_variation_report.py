"""Compare normal score scale estimates while preserving existing warnings."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .shared_field_cache import load
from .shared_field_regions import Decision, resize
from .shared_field_variation import Variation
from .shared_texture_consistency_report import add, summary


def evaluate(root, folder):
    valid, maps, paths, shapes = load(root, folder)
    archive = Path("shared_field_regions_results.txt").read_text().splitlines()
    for i, seed in enumerate([42, 7]):
        prefix = f"{root.name} net{seed}"
        model = Decision(valid[:, i])
        variation = Variation(valid[:, i])
        rows = {}
        for path, m, shape in zip(paths, maps[:, i], shapes, strict=True):
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            base = {
                k: mask & (value > limits[0])
                for k, _, mask, value, limits in model.candidates(m)
            }
            raw = base["raw_sum"]
            prior = raw if raw.any() else base["relative_sum"]
            predictions = {"fallback_relative_sum": prior}
            for name, mask in variation.detect(m):
                predictions[name] = mask
                predictions["after_raw_" + name] = raw if raw.any() else mask
                predictions["after_both_" + name] = prior if prior.any() else mask
            add(
                rows,
                group,
                truth,
                {k: resize(v, truth.shape) for k, v in predictions.items()},
            )
        lines = list(summary(prefix, rows))
        if lines[0] not in archive:
            raise ValueError("Prior predictions changed")
        yield from lines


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
    file = Path("shared_field_variation_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
