"""Compare full-grid and sampled supervision on real warnings and fresh edits."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_stroke_detail import Previous, Review, dice, dilate, encode, exercise, grow
from .shared_surface_shading import parts_for
from .shared_surface_shading_report import evaluate


def benchmark(root, seed, review, predict, audit=None):
    baseline = next(
        " ".join(line.split()[3:])
        for line in Path(f"shared_stroke_weights_{seed}.txt").read_text().splitlines()
        if " benchmark regularized " in line
    )
    yield from evaluate(root, seed, review, predict, baseline, audit)


def challenge(review, images, seed, name):
    rows = []
    for p, maps, t in exercise(review.net, review.heads, images, seed + 5000):
        opts = [
            p,
            dilate(p),
            *[z > 0 for z in maps],
            *[grow(p, z, l) for z, l in zip(maps, review.levels, strict=True)],
        ]
        rows.append([not t[::2, ::2].any(), *[dice(v, t) for v in opts]])
    values = np.array(rows)
    lost = values[:, 0] > 0
    for method, s in zip(
        (
            "original",
            "dilation",
            "raw",
            "sampled",
            "full",
            "grow_raw",
            "grow_sampled",
            "grow_full",
        ),
        values[:, 1:].T,
        strict=True,
    ):
        yield f"{seed} {name} {method} {len(s)} {np.count_nonzero(s)} {s.mean():.3f} {lost.sum()} {np.count_nonzero(s[lost])}"


@torch.no_grad()
def background(review, images, seed, name):
    rng = np.random.default_rng(seed + 6000)
    areas = []
    for im in images:
        crops = []
        for _ in range(4):
            y, x = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            crops.append(im[y : y + 96, x : x + 96])
        features, z = encode(review.net, crops)
        heads = [
            torch.nn.functional.pixel_shuffle(h(features), 2)[:, 0].numpy()
            for h in review.heads
        ]
        for coarse, sampled, full in zip(z[:, 0].numpy(), *heads, strict=True):
            original = cv.resize((coarse > 0).astype("f"), (96, 96)) > 0.5
            areas.append(
                [
                    original.sum(),
                    (sampled > 0).sum(),
                    (full > 0).sum(),
                    grow(original, full, review.levels[-1]).sum(),
                ]
            )
    for key, col in zip(
        ("original", "sampled", "full", "grow_full"), np.array(areas).T, strict=True
    ):
        yield f"{seed} {name} clean_{key} {len(col)} {np.count_nonzero(col)} {col.mean():.3f}"


def run(roots, seed):
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    paths = [sorted(r.glob("train/good/*.png")) for r in roots]
    originals = [np.stack([read(p) for p in ps[:96]]) for ps in paths]
    held = [[read(p) for p in sorted(r.glob("validation/good/*.png"))] for r in roots]
    for j, root in enumerate(roots):
        valid = np.stack(held[j])
        if not parts_for(originals[j], valid, seed):
            continue
        model = Previous.learn(
            [v for i, v in enumerate(originals) if i != j],
            originals[j],
            valid,
            seed,
            extra=map(read, paths[j][96:]),
        )
        review = Review.learn(model.review.base.net, originals[j], seed, controls=True)
        yield from benchmark(
            root, seed, review, lambda _, im, model=model: model.predict(im)
        )
        for dest, images in zip(roots, held, strict=True):
            yield from challenge(review, images, seed, dest.name)
            yield from background(review, images, seed, dest.name)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)
