"""Evaluate texture and shape checks on recurring items."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_cut_texture import Check, cut, ordered
from .shared_landmark_filter import Inspector


def challenge(check, paths, seed, *, edit=cut.slit, label="challenge", trial_seed=815):
    """Report per-crop alarms and overlap on paired clean and edited crops."""
    rng = np.random.default_rng(trial_seed)
    bank = cut.collect((read(path) for path in paths), check.base.parts)
    rows = {key: [] for key in check.methods if key != "prior"}
    for role in ordered(bank):
        if role not in check.base.calibration.mean:
            continue
        row = bank[role]
        edits = [edit(c, c, rng) for c in row]
        clean = cut.scores(check.base.net, row)
        changed = cut.scores(check.base.net, [c for c, _ in edits])

        def predict(c, z, role=role):
            masks = {key: np.zeros((80, 80), bool) for key in rows}
            for name, m in check.patches(role, c, z, 80):
                masks[name] |= m
            return masks

        for c, (altered, truth), a, b in zip(row, edits, clean, changed, strict=True):
            alarms = predict(c, a)
            for key, mask in predict(altered, b).items():
                hits = (truth & mask).sum()
                rows[key].append(
                    (
                        alarms[key].any(),
                        hits > 0,
                        200 * hits / (mask.sum() + truth.sum()),
                    )
                )
    for key, records in rows.items():
        if records:
            clean, hits, dice = zip(*records, strict=True)
            print(
                seed,
                label,
                key,
                len(records),
                sum(clean),
                sum(hits),
                f"{np.mean(dice):.3f}",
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

    evaluate(
        roots,
        seed,
        cache,
        "shared_landmark_filter",
        Inspector,
        fit,
        audit=audit,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
