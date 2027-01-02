"""Audit shading and texture on learned components in five collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_pigment_report import recount
from .shared_surface_shading import Previous, Review, collect, edit, response
from .shared_texture_consistency_report import add


def challenge(root, seed, review, valid):
    held = collect(valid, review.parts)
    for mode in ("tear", "pit"):
        rng = np.random.default_rng(seed + 17)
        rows = []
        for role, images in held.items():
            if role not in review.thresholds or not images:
                continue
            edited, truth = zip(
                *(edit(image, rng, mode) for image in images), strict=True
            )
            for image, target, z in zip(
                edited, truth, response(review.net, edited), strict=True
            ):
                out = np.zeros((len(review.modes), *target.shape), bool)
                for mask, flags in review.decisions(role, image, z):
                    patch = cv.resize(mask.astype("f"), target.shape[::-1]) > 0.5
                    out[list(flags)] |= patch
                hits = (out * target).sum((1, 2))
                rows.append(200 * hits / (target.sum() + out.sum((1, 2))))
        if rows:
            for name, col in zip(review.modes, np.stack(rows).T, strict=True):
                print(
                    seed,
                    root.name,
                    mode,
                    name,
                    len(col),
                    np.count_nonzero(col),
                    f"{col.mean():.3f}",
                    file=sys.stderr,
                    flush=True,
                )


def evaluate(root, seed, review, predict, baseline, audit=None):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        prior = predict(path, im)
        results = review.options(im, prior)
        label = path.parent.name
        truth = (
            np.zeros_like(prior)
            if label == "good"
            else load_mask(root, label, path, im.shape[:2])
        )
        add(rows, label, truth, results)
        if audit is not None:
            audit(path, results, truth)
    for name, row in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in row
                if label == "structural_anomalies"
            ]
        )
        result = f"{recount(row)} {avg:.3f}"
        if name == "prior" and result != baseline:
            raise ValueError((root.name, result, baseline))
        yield f"{seed} {root.name} {name} {result}"


def run(roots, seed, *, compare=False):
    baseline = {
        row[1]: " ".join(row[3:])
        for row in (
            line.split()
            for line in Path(f"shared_fragment_match_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[2] in ("joint", "unchanged")
    }
    if len(roots) != 5 or baseline.keys() != {r.name for r in roots}:
        raise ValueError("Provide the five product roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    originals = [np.stack([read(p) for p in group[:96]]) for group in paths]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        review = Review.learn(originals[j], valid, seed)
        if review is None:
            yield f"{seed} {root.name} unchanged {baseline[root.name]}"
            continue
        review.calibrate(map(read, paths[j][96:]))
        if compare:
            from .shared_shading_confidence import WEIGHTS, Comparison

            review = Comparison.from_review(
                review, originals[j], valid, map(read, paths[j][96:]), seed
            )
            print(
                seed,
                root.name,
                "weight",
                f"{WEIGHTS[review.index]:.2f}",
                file=sys.stderr,
            )
        challenge(root, seed, review, valid)
        model = Previous.learn(
            [b for i, b in enumerate(originals) if i != j],
            originals[j],
            valid,
            seed,
            extra=map(read, paths[j][96:]),
        )

        def audit(path, results, truth, review=review, root=root):
            from .shared_shading_confidence import diagnose

            if (
                path.parent.name == "structural_anomalies"
                and not (results["calibrated"] & truth).any()
            ):
                counts = diagnose(review, read(path), results["prior"], truth)
                print(seed, root.name, "miss", path.stem, *counts, file=sys.stderr)

        yield from evaluate(
            root,
            seed,
            review,
            lambda _, im, model=model: model.predict(im),
            baseline[root.name],
            audit if compare else None,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare learned shading confidence and reflection agreement",
    )
    args = parser.parse_args()
    for line in run(args.roots, args.seed, compare=args.compare):
        print(line, flush=True)
