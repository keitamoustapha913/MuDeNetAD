"""Measure missed side damage and the effect of verifying repeated texture."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_occupancy_strip import find_model
from .shared_outline_choice import Inspector
from .shared_roaming import Moving
from .shared_thread_damage import (
    Damage,
    edit,
    outline,
    poses,
    repeating,
    supported,
    warning,
)


def challenge(check, groups, seed):
    """Evaluate every additional healthy photo and simulated chips on its tracked parts."""
    rng = np.random.default_rng(seed + 1)
    alarms = np.zeros(2, int)
    scores = []
    for group in groups:
        flags = np.zeros(2, bool)
        for p, end in group:
            value, side, peak = warning(check.detector, p.crop)
            if value > check.limits[1] and repeating(p.crop):
                patch = outline(check.segmenter, p.crop, side, peak)
                flags |= [patch.any(), supported(p.crop, patch, peak)]
            if not repeating(p.crop):
                continue
            x, truth = edit(p, end, rng, pixels=True)
            crop = np.rint((x[:33] + 1) * 100).clip(0, 255).astype("B")
            value, side, peak = warning(check.detector, crop)
            before = after = 0.0
            if value > check.limits[1] and repeating(crop):
                patch = outline(check.segmenter, crop, side, peak)
                before = (
                    200
                    * np.count_nonzero(patch[:24] & truth)
                    / (patch.sum() + truth.sum())
                )
                if supported(crop, patch, peak):
                    after = before
            scores.append([before, after])
        alarms += flags
    for name, total, values in zip(
        ("texture", "joint"), alarms, np.asarray(scores).reshape(-1, 2).T, strict=True
    ):
        print(
            seed,
            name,
            len(groups),
            total,
            len(values),
            np.count_nonzero(values),
            f"{values.mean() if len(values) else 0:.3f}",
            file=sys.stderr,
            flush=True,
        )


def run(roots, seed, cache=None, cached_model=None, *, audit=None):
    def fit(base, images, valid, seed):
        model = find_model(base) if base is not None else cached_model
        return Damage.learn(model, images, valid, seed)

    def evaluate_extra(root, check, n, seed):
        extra = sorted(root.glob("train/good/*.png"))[n:]
        challenge(check, [list(poses(read(p), check.model)) for p in extra], seed)

    evaluate(
        roots,
        seed,
        cache,
        "shared_outline_choice",
        Inspector,
        Moving.learn,
        fit_on_base=fit,
        audit=audit,
        audit_fit=evaluate_extra,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
