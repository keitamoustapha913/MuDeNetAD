"""Recount color-only predictions and their effect on empty warnings."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from context_cell_review_verify import reference_counts
from context_density_audit import summarize, summarize_runs, supplement
from context_unmix_balance import guarded
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def records(data, truth):
    if len(data) != len(truth) or {row[0] for row in data} != truth.keys():
        raise ValueError("Different products")
    runs = {f"{seed}_{mode}": {} for seed in ("42", "7") for mode in ("peak", "mass")}
    for product, actual, results in data:
        if actual != truth[product] or set(results) != {"42", "7"}:
            raise ValueError("Different coverage")
        for seed, (peak, level, limit, rows) in results.items():
            for mode, alerts in zip(("peak", "mass"), rows, strict=True):
                if (
                    peak < level
                    or limit < 0
                    or not alerts.keys() <= actual.keys()
                    or any(
                        v[0] != actual[k] or not 0 <= v[1] <= min(v[0], v[2])
                        for k, v in alerts.items()
                    )
                ):
                    raise ValueError("Invalid prediction")
                runs[seed + "_" + mode][product] = {
                    k: alerts.get(k, [n, 0, 0]) for k, n in actual.items()
                }
    for seed in ("42", "7"):
        runs[seed + "_joint"] = {
            p: {
                k: v if runs[seed + "_mass"][p][k][2] else [v[0], 0, 0]
                for k, v in photos.items()
            }
            for p, photos in runs[seed + "_peak"].items()
        }
    return runs


def audit(data, root=None):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    runs = records(data, truth)
    yield from summarize_runs(runs)
    if root is not None:
        oval = guarded(root)
        for key, products in runs.items():
            name, before = reference_counts(oval, key.split("_")[0])
            updated = supplement(before, products[name])
            yield key, "cells", *summarize(report({name: updated})["all"])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in audit(
        load("context_palette_results.txt"),
        Path(sys.argv[1]) if len(sys.argv) > 1 else None,
    ):
        print(*row, flush=True)
