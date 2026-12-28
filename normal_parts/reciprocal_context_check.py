"""Compare normal-only masked predictors on individual photographs."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import reciprocal as pair
from . import reciprocal_context as context
from . import reciprocal_footprint as footprint
from . import reciprocal_position as position
from .data import load_normals, read


def regions(model, errors, calibration, photos):
    # Attribute each alert to regions above their own healthy maximum.
    active = errors > calibration.max(0)
    active &= (errors.mean(1) > calibration.mean(1).max())[:, None]
    return (active.astype("f") @ model.weights.numpy().T).reshape(photos.shape[:3])


def localization(coarse, groups, truth, target="logical_anomalies"):
    per_image = []
    hits = predicted = actual = overlap = 0
    for i, group in enumerate(groups):
        if target != "combined" and group not in ("good", target):
            continue
        mask = truth[i]
        pred = (
            cv.resize(coarse[i], mask.shape[::-1], interpolation=cv.INTER_LINEAR) > 0.5
        )
        hit = int((pred & mask).sum())
        if group != "good":
            per_image.append(2 * hit / max(1, int(pred.sum() + mask.sum())))
        hits += hit
        predicted += int(pred.sum())
        actual += int(mask.sum())
        overlap += int(hit > 0)
    return (
        overlap,
        round(2 * hits / max(1, predicted + actual), 5),
        round(float(np.mean(per_image)), 5),
    )


DEFAULT_SEEDS = (42, 7, 13)


def evaluate(train, val, test, groups, truth, *, spatial=False, seeds=DEFAULT_SEEDS):
    grid = pair.downsample(train)
    held = np.arange(len(grid)) % 5 == 0
    candidate = pair.regions(grid[~held])
    if candidate is None:
        print("No pair")
        return
    parts, axis = candidate
    features = pair.describe(grid, parts)
    data = context.pixels(grid)
    validation = pair.downsample(val)
    photos = pair.downsample(test)
    for seed in seeds:
        if not (pair.skill(features[~held], features[held], seed) > 0).all():
            print(seed, "no predictive pair")
            continue
        radius, w = context.extent(data, parts, seed)
        initial, base = context.extent(data, parts, seed, steps=0)
        print(seed, initial, radius, flush=True)
        for name, weights in [("initial", base), ("pair", w[:, :2]), ("context", w)]:
            model = context.fit(data, weights, seed)
            calibration = model.errors(validation)
            limit = calibration.mean(1).max()
            errors = model.errors(photos)
            scores = errors.mean(1)
            good, logical, damage = [
                scores[groups == g]
                for g in ("good", "logical_anomalies", "structural_anomalies")
            ]
            diff = logical[:, None] - good
            auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()
            coarse = regions(model, errors, calibration, photos)
            print(
                name,
                round(float(auc), 5),
                *[int((v > limit).sum()) for v in (good, logical, damage)],
                localization(coarse, groups, truth),
                flush=True,
            )

            if not spatial or name != "context":
                continue
            for label, kwargs in [
                ("random", {"steps": 0}),
                ("shuffled", {"shuffle": True}),
                ("learned", {}),
            ]:
                detector = position.fit(grid, validation, axis, seed, **kwargs)
                if detector is None:
                    print(label, "no position")
                    continue
                extra = detector.masks(photos)
                # Retain existing context warnings. Position only fills blanks.
                combined = np.where(
                    (scores > limit)[:, None, None], coarse, extra.astype("f")
                )
                warnings = (scores > limit) | extra.any((1, 2))
                print(
                    label,
                    round(detector.limit, 3),
                    *[
                        int(warnings[groups == g].sum())
                        for g in ("good", "logical_anomalies", "structural_anomalies")
                    ],
                    localization(combined, groups, truth),
                    flush=True,
                )

                if label == "learned":
                    for mode, maps in footprint.refine(
                        grid,
                        validation,
                        photos,
                        axis,
                        seed,
                        combined,
                        scores > limit,
                        native=(train, val, test),
                    ).items():
                        keep = np.array([not mask.all() for mask in truth])
                        reduced = localization(
                            [m for m, use in zip(maps, keep, strict=True) if use],
                            groups[keep],
                            [
                                mask
                                for mask, use in zip(truth, keep, strict=True)
                                if use
                            ],
                        )
                        print(
                            mode,
                            sum(
                                bool((m > 0.5).any())
                                for m, g in zip(maps, groups, strict=True)
                                if g == "good"
                            ),
                            localization(maps, groups, truth),
                            "excluding whole",
                            reduced,
                            "structural",
                            localization(maps, groups, truth, "structural_anomalies"),
                            "combined",
                            localization(maps, groups, truth, "combined"),
                            flush=True,
                        )


def run(root, spatial=False, seeds=DEFAULT_SEEDS):
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    test = [read(p) for p in paths]
    groups = np.array([p.parent.name for p in paths])
    truth = [
        load_mask(root, g, p, im.shape[:2])
        if g != "good"
        else np.zeros(im.shape[:2], bool)
        for g, p, im in zip(groups, paths, test, strict=True)
    ]
    evaluate(train, val, test, groups, truth, spatial=spatial, seeds=seeds)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--spatial", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        help="Repeat to run selected training starts",
    )
    parser.add_argument("roots", nargs="+")
    args = parser.parse_args()
    for path in args.roots:
        print(Path(path).name)
        run(Path(path), args.spatial, args.seed or DEFAULT_SEEDS)
