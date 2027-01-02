"""Compare shape recovery on real damage and three simulated exercises."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_roaming import Moving
from .shared_thread_context_report import reflected
from .shared_thread_extent import MODES, Extent, dice, simulated, thread


def challenge(check, groups, seed):
    print(seed, "level", check.level, file=sys.stderr, flush=True)
    for kind, offset in [("deformed", 4), ("chip", 1), ("reflected", 3)]:
        rng = np.random.default_rng(seed + offset)
        scores = []
        for group in groups:
            for pose, end in group:
                if not thread.repeating(pose.crop):
                    continue
                if kind == "reflected":
                    crop, truth = reflected(pose, end, rng)
                else:
                    crop, truth = simulated(
                        pose, end, rng, distorted=kind == "deformed"
                    )
                masks = check.select(crop)
                scores.append([dice(masks[name], truth) for name in MODES])
        for name, values in zip(
            MODES, np.asarray(scores).reshape(-1, len(MODES)).T, strict=True
        ):
            print(
                seed,
                kind,
                name,
                len(values),
                np.count_nonzero(values),
                f"{values.mean() if len(values) else 0:.3f}",
                file=sys.stderr,
                flush=True,
            )


def run(roots, seed, cache=None, cached_model=None, *, audit=None):
    def fit(base, images, valid, seed):
        model = thread.strip.find_model(base) if base is not None else cached_model
        return Extent.learn(model, images, valid, seed)

    def extra(root, check, n, seed):
        paths = sorted(root.glob("train/good/*.png"))[n:]
        challenge(
            check,
            [list(thread.poses(read(p), check.context.check.model)) for p in paths],
            seed,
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
