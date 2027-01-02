"""Compare opposite-side support and learned chip measurements."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_roaming import Moving
from .shared_thread_context import MODES, Context, thread


def reflected(p, end, rng):
    """Expose texture sampled next to the part inside a rounded cut on either side."""
    flip = rng.random() < 0.5
    view = p.crop[::-1] if flip else p.crop
    y, x = np.ogrid[: len(view), : view.shape[1]]
    center = rng.integers(32, end + 16)
    width = rng.uniform(8, 40)
    depth = rng.uniform(8, 21)
    truth = (
        ((y / depth) ** 2 + ((x - center) / width) ** 2 < 1)
        & (x >= 32)
        & (x < end + 16)
    )
    donor = cv.copyMakeBorder(view[:4], 0, len(view) - 4, 0, 0, cv.BORDER_REFLECT)
    alpha = cv.GaussianBlur(truth.astype("f"), (0, 0), rng.uniform(0.5, 1.5))
    crop = np.rint(view * (1 - alpha) + donor * alpha).astype("B")
    return (crop[::-1], truth[::-1]) if flip else (crop, truth)


def stress(context, groups, seed):
    rng = np.random.default_rng(seed + 3)
    scores = []
    for group in groups:
        for p, end in group:
            if not thread.repeating(p.crop):
                continue
            crop, truth = reflected(p, end, rng)
            check = context.check
            score, side, peak = thread.warning(check.detector, crop)
            previous = np.zeros_like(crop)
            if score > check.limits[1] and thread.repeating(crop):
                patch = thread.outline(check.segmenter, crop, side, peak)
                if thread.supported(crop, patch, peak):
                    previous = patch
            current = context.select(crop)["joint"]
            scores.append(
                [
                    200 * np.count_nonzero(m & truth) / (m.sum() + truth.sum())
                    for m in (previous, current)
                ]
            )
    for name, values in zip(
        ("old_reflected", "new_reflected"),
        np.asarray(scores).reshape(-1, 2).T,
        strict=True,
    ):
        print(
            seed,
            name,
            len(values),
            np.count_nonzero(values),
            f"{values.mean() if len(values) else 0:.3f}",
            file=sys.stderr,
            flush=True,
        )


def challenge(context, groups, seed):
    stress(context, groups, seed)
    rng = np.random.default_rng(seed + 1)
    alarms = np.zeros(len(MODES), int)
    scores = []
    for group in groups:
        flags = np.zeros(len(MODES), bool)
        for p, end in group:
            if not thread.repeating(p.crop):
                continue
            flags |= [v.any() for v in context.select(p.crop).values()]
            x, truth = thread.edit(p, end, rng, pixels=True)
            crop = np.rint((x[:33] + 1) * 100).clip(0, 255).astype("B")
            scores.append(
                [
                    200
                    * np.count_nonzero(patch[:24] & truth)
                    / (patch.sum() + truth.sum())
                    for patch in context.select(crop).values()
                ]
            )
        alarms += flags
    for name, total, values in zip(
        MODES, alarms, np.asarray(scores).reshape(-1, len(MODES)).T, strict=True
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
        model = thread.strip.find_model(base) if base is not None else cached_model
        return Context.learn(model, images, valid, seed)

    def extra(root, check, n, seed):
        paths = sorted(root.glob("train/good/*.png"))[n:]
        challenge(
            check, [list(thread.poses(read(p), check.check.model)) for p in paths], seed
        )

    evaluate(
        roots,
        seed,
        cache,
        "shared_outline_choice",
        thread.Previous,
        Moving.learn,
        fit_on_base=fit,
        audit=audit,
        audit_fit=extra,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
