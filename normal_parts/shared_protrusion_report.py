"""Measure network and shape agreement on real photos and simulated additions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_protrusion import Check, Previous, edit, inputs


def challenge(check, paths, seed):
    rng = np.random.default_rng(591)
    records = {
        name: {kind: [] for kind in ("clean", "hard", "soft")}
        for name in check.methods[1:]
    }
    for p in paths:
        c, _ = inputs(read(p), check.zone)
        for name, m in check.predict(c).items():
            records[name]["clean"].append(m.any())
        for kind in ("hard", "soft"):
            edited, target = edit(c, rng, kind == "soft")
            if not target.any():
                continue
            for name, m in check.predict(edited).items():
                records[name][kind].append(
                    200 * (m & (target > 0)).sum() / (m.sum() + target.sum())
                )
    for name, row in records.items():
        for kind in ("hard", "soft"):
            ds = row[kind]
            if ds:
                print(
                    seed,
                    kind,
                    name,
                    len(row["clean"]),
                    sum(row["clean"]),
                    len(ds),
                    np.count_nonzero(ds),
                    f"{np.mean(ds):.3f}",
                    file=sys.stderr,
                    flush=True,
                )


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Check.learn(images, valid, seed)
        if check is not None:
            challenge(check, sorted(root.glob("train/good/*.png"))[96:], seed)
        return check

    evaluate(roots, seed, cache, "shared_part_bend", Previous, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
