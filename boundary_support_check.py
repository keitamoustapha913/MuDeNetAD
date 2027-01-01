"""Use disjoint healthy source photos to audit simulated expansion decisions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from boundary_chain import fit_strips
from boundary_chain_report import gate
from boundary_strip import bounded
from boundary_support_vote import permit, synthetic


def audit(rows, model, minimum):
    scores = {name: [0, 0, 0, 0.0] for name in ("raw", "cap", "net", "strict")}
    for a, n, h, groups, hits in rows:
        extra = sum(groups[minimum - 1 :])
        if not extra:
            continue
        gain = 2 * (h + sum(hits[minimum - 1 :])) / (a + n + extra) - 2 * h / (a + n)
        for name, keep in (
            ("raw", True),
            ("cap", bounded(a, a + extra)),
            ("net", permit(model, a, groups, minimum)),
            ("strict", permit(model, a, groups, minimum, 0.9)),
        ):
            if keep:
                d = scores[name]
                d[0] += 1
                d[1] += int(gain > 0)
                d[2] += int(gain < 0)
                d[3] += 100 * gain
    return {k: [*v[:3], round(v[3] / len(rows), 5)] for k, v in scores.items()}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    nets = fit_strips(roots)
    for seed in (42, 7):
        model = gate(seed)
        rows = list(synthetic(roots, nets, seed, held=True))
        print(
            json.dumps([seed, len(rows), [audit(rows, model, i) for i in range(1, 5)]])
        )
