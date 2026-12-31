"""Finish a live evaluation without caching the final model's unused transfer landmarks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts import live_layout, live_resume
from normal_parts.live_evaluate import report


def finish(directory, roots, seed):
    roots = [r.resolve() for r in roots]
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Need distinct collections for transfer")
    signature = (directory / "manifest.json").read_bytes()
    manifest = json.loads(signature)
    if live_resume.manifest(roots, seed) != manifest:
        raise ValueError("Checkpoint inputs changed")
    prepared, results = [], {}
    for i, root in enumerate(roots[:-1]):
        rows, train = live_resume.read_rows(
            directory / f"product-{i}.counts",
            signature,
            manifest["products"][i]["keys"],
        )
        prepared.append((None, {"train": train}))
        results[root.name] = rows
    last = roots[-1]
    prepared.append(live_layout.prepare(last, seed))
    landmarks = prepared[-1][1]["train"]
    if (
        not np.isfinite(landmarks[..., :2]).all()
        or np.isnan(landmarks).any()
        or np.isposinf(landmarks).any()
    ):
        raise ValueError("Invalid landmarks")
    unavailable = int(np.isneginf(landmarks[..., 2]).sum())
    print(last.name, unavailable, "unavailable scores", file=sys.stderr, flush=True)
    rows = live_resume.measure(
        last, live_resume.fit_one(roots, prepared, seed, len(roots) - 1)
    )
    if list(rows) != manifest["products"][-1]["keys"]:
        raise ValueError("Incomplete final collection")
    results[last.name] = rows
    if live_resume.manifest(roots, seed) != manifest:
        raise ValueError("Inputs changed during evaluation")
    return dict(
        seed=seed, unavailable=unavailable, final_counts=rows, **report(results)
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    directory = Path(sys.argv[1])
    summary = finish(directory, list(map(Path, sys.argv[3:])), int(sys.argv[2]))
    print(json.dumps(summary, allow_nan=False))
