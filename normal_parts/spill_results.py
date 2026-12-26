"""Check the cost of suppressing smooth regions near repetitive warnings."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .consensus_band_results import (
    GROUPS,
    brief,
    estimate,
    load_normals,
    read,
    recount,
    replay,
    summarize,
)
from .spill import correct, fit


def compare(ref, branches, previous, edits):
    rows = {
        k: recount(v, branches[k], GROUPS, None)
        if k in branches
        else estimate(v, GROUPS)
        for k, v in ref.items()
    }
    for stage, updates in [("before", previous), ("after", edits)]:
        revised = rows.copy()
        for k, changes in updates.items():
            revised[k] = rows[k].copy()
            for ids, counts in changes:
                revised[k][ids] = counts
        if stage == "before":
            prior = revised
        for k, v in revised.items():
            diff = prior[k] - v
            if diff.any():
                print(
                    k,
                    (diff != 0).any(1).sum(),
                    diff[[0, -1], 1:].tolist(),
                    diff[:, 1:].sum(0).tolist(),
                )
        reports = [
            summarize({k: v[j].tolist() for k, v in revised.items()})
            for j in range(len(GROUPS))
        ]
        values = np.array([r["structural_anomalies"]["dice"] for r in reports])
        if stage == "before":
            base = values
        print(
            stage,
            brief(reports[0]),
            brief(reports[-1]),
            np.median(values),
            sum(values > 85),
            sum(values > base),
            sum(values < base),
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    branches = read(Path("normal_parts_branch_votes.json.xz"))
    previous = read(Path("normal_parts_consensus_band.json.xz"))
    protect = "--unprotected" not in sys.argv
    if not protect:
        sys.argv.remove("--unprotected")
    path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        seed = int(sys.argv[2])
        root, main, extra, second, dim = map(Path, sys.argv[3:])
        model = fit(load_normals(root / "train/good"), seed)
        print("limit", model.limit, flush=True)
        edits = replay(
            root,
            [main, extra, second],
            dim,
            seed,
            ref,
            branches,
            lambda im, m: correct(model, im, m, protect=protect),
        )
        with lzma.open(path, "xt") as f:
            json.dump(edits, f)
    compare(ref, branches, previous, read(path))
