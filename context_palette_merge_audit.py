"""Verify direct fallback counts and compare outline choices."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from context_cell_review_verify import reference_counts
from context_density_audit import summarize, supplement
from context_palette_audit import records
from context_unmix_balance import guarded
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def compare(data, prior, color):
    name, seed, base, changes = data
    if base != supplement(prior, color) or set(changes) != {
        k for k, v in color.items() if v[2]
    }:
        raise ValueError("Direct result disagrees with stage counts")
    for key, rows in changes.items():
        if (
            len(rows) != 9
            or rows[0] != base[key]
            or rows[2] != color[key]
            or any(row[0] != base[key][0] for row in rows)
        ):
            raise ValueError("Unexpected proposal")
    for i, outline in enumerate(("blur", "raw", "peak")):
        for j, policy in enumerate(("empty", "smaller", "color")):
            updated = base | {k: v[3 * i + j] for k, v in changes.items()}
            yield seed, outline, policy, *summarize(report({name: updated})["all"])


def audit(root):
    oval = guarded(root)
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    colors = records(load("context_palette_results.txt"), truth)
    for seed in ("42", "7"):
        [data] = load(f"context_palette_merge_{seed}.txt")
        name, prior = reference_counts(oval, seed)
        if data[:2] != [name, int(seed)]:
            raise ValueError("Different fit")
        yield from compare(data, prior, colors[seed + "_joint"][name])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in audit(Path(sys.argv[1])):
        print(*row)
