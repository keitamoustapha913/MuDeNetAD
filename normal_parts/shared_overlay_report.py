"""Compare peak-based and learned overlay checks across all five collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_overlay import Check, collect, content, scores, simulated
from .shared_patch_completion import Inspector


def challenge(check, crops, seed, *, trial_seed=998, label="overlay", analyze=None):
    clean = scores(check.net, crops)
    edited, targets = simulated(check.net, crops, trial_seed)
    rows = {name: [] for name in check.methods if name != "prior"}
    for a, b, truth, u, v in zip(
        clean,
        edited,
        targets,
        check.decisions(clean),
        check.decisions(edited),
        strict=True,
    ):
        alarms = dict(check.patches(a, 80, u))
        masks = dict(check.patches(b, 80, v))
        for name, row in rows.items():
            mask = masks.get(name, np.zeros_like(truth))
            hits = (mask & truth).sum()
            row.append(
                (
                    name in alarms and alarms[name].any(),
                    hits > 0,
                    200 * hits / (mask.sum() + truth.sum()),
                )
            )
    if analyze is not None:
        analyze(seed, label, targets, rows)
    for name, row in rows.items():
        false, hits, dice = zip(*row, strict=True)
        print(
            seed,
            label,
            name,
            check.level,
            len(row),
            sum(false),
            sum(hits),
            f"{np.mean(dice):.3f}",
            file=sys.stderr,
            flush=True,
        )


def run(
    roots,
    seed,
    cache=None,
    *,
    audit=None,
    model=Check,
    trials=(("overlay", 998),),
    analyze=None,
):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = model.learn(images, valid, seed)
        if check is not None:
            paths = sorted(root.glob("train/good/*.png"))[96:]
            crops = content(collect((read(p) for p in paths), check.parts))
            if crops:
                for label, trial_seed in trials:
                    challenge(
                        check,
                        crops,
                        seed,
                        label=label,
                        trial_seed=trial_seed,
                        analyze=analyze,
                    )
        return check

    evaluate(roots, seed, cache, "shared_patch_completion", Inspector, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
