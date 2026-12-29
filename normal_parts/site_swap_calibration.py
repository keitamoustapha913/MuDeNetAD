"""Separate the effects of ranking, grid resolution and alarm calibration."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import normal
from .site_distant_swap import DistantPairs, examples, fit, swaps
from .site_distant_swap_check import measure
from .site_distant_swap_dice import summarize


def areas(truth, side=16):
    ids = cv.resize(
        np.arange(side * side, dtype="f").reshape(side, side),
        truth.shape[::-1],
        interpolation=cv.INTER_NEAREST,
    ).astype(int)
    return (
        np.bincount(ids.ravel(), minlength=side * side),
        np.bincount(ids[truth.astype(bool)], minlength=side * side),
    )


@dataclass
class Study:
    reference: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    area: np.ndarray
    hit: np.ndarray
    simulated: list | None = None


def collect(roots):
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    for root in roots:
        train = normal(root, "train")
        model = DistantPairs.learn(train[:-72])
        data = torch.cat(
            [
                examples(model, train[-72:], seed, spatial=True, relocate=seed % 2 == 1)
                for seed in range(8)
            ]
        )
        groups[root] = model, data, train[-72:]
        print(root.name, "ready", flush=True)
    for root, (model, _, reference) in groups.items():
        others = [data for key, (_, data, _) in groups.items() if key != root]
        nets = [fit(others, s) for s in (42, 7)]

        def maps(grids, model=model, nets=nets):
            return measure(model, grids, nets).reshape(4, len(grids), -1)

        features = []
        sizes = []
        for group in ("good", "logical_anomalies"):
            for path in sorted((root / "test" / group).glob("*.png")):
                im = read(path)
                truth = (
                    np.zeros(im.shape[:2], bool)
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                features.append(describe(im))
                sizes.append(areas(truth))
        area, hit = np.stack(sizes).transpose(1, 0, 2)
        test = np.concatenate(
            [maps(np.stack(features[i : i + 32])) for i in range(0, len(features), 32)],
            axis=1,
        )
        simulated = []
        for width in (2, 4, 6):
            for relocate in (False, True):
                moved, mask, donor = swaps(reference, 1000 + width, width)
                if relocate:
                    _, source, _ = swaps(reference, 2000 + width, width)
                    moved[mask] = reference[donor][source]
                simulated.append((maps(moved), mask.reshape(len(mask), -1)))
        yield (
            root.name,
            Study(
                maps(reference),
                maps(normal(root, "validation")),
                test,
                area,
                hit,
                simulated,
            ),
        )
        print(root.name, "evaluated", flush=True)


def ceiling(score, area, hit):
    """Best pooled Dice using one threshold, including all ties together."""
    if not hit.any():
        return 0.0
    order = np.argsort(-score.ravel())
    ranked = score.ravel()[order]
    ends = np.r_[ranked[1:] != ranked[:-1], True]
    dice = (
        200 * hit.ravel()[order].cumsum() / (area.ravel()[order].cumsum() + hit.sum())
    )
    return float(dice[ends].max())


def bounds(study, score):
    """Label-dependent diagnostics. No fitted alarm uses these quantities."""
    a, h = study.area, study.hit
    good = h.sum(1) == 0
    best = [
        ceiling(s, p, t)
        for s, p, t in zip(score[~good], a[~good], h[~good], strict=True)
    ]
    return ceiling(score, a, h), np.mean(best)


def evaluate(study, masks):
    a, h = study.area, study.hit
    good = h.sum(1) == 0
    predicted = (masks * a).sum(1)
    overlap = (masks * h).sum(1)
    total = predicted + h.sum(1)
    return np.array(
        [
            200 * overlap.sum() / total.sum(),
            (200 * overlap[~good] / total[~good]).mean(),
            (overlap > 0).sum(),
            (predicted[good] > 0).sum(),
        ]
    )


def standardize(reference, query):
    scale = reference.std(0)
    return (query - reference.mean(0)) / np.maximum(
        scale, max(0.001, np.median(scale) * 0.5)
    )


def report(study):
    print("best grid", np.round(bounds(study, study.hit / study.area), 3))
    for name, i in [("local", 0), ("pair", 1), ("mixed42", 2), ("mixed7", 3)]:
        ref, val, test = study.reference[i], study.validation[i], study.test[i]
        for mode, v, t in [
            ("raw", val, test),
            ("site", standardize(ref, val), standardize(ref, test)),
        ]:
            print(
                name,
                mode,
                np.round(bounds(study, t), 3),
                np.round(evaluate(study, t > v.max()), 3),
            )


WIDTHS = (1, 3, 5, 7)


def smooth(q, k):
    if k == 1:
        return q
    return np.stack(
        [
            cv.blur(row.reshape(16, 16), (k, k), borderType=cv.BORDER_REFLECT).ravel()
            for row in q
        ]
    )


def choose(simulated, validation, index):
    """Select by mean grid Dice on synthetic swaps using a healthy alarm per width."""
    values = []
    for width in WIDTHS:
        limit = smooth(validation, width).max()
        quality = []
        for maps, mask in simulated:
            predicted = smooth(maps[index], width) > limit
            quality.extend(
                200 * (predicted & mask).sum(1) / (predicted.sum(1) + mask.sum(1))
            )
        values.append(np.mean(quality))
    return WIDTHS[int(np.argmax(values))], np.array(values)


def predictions(val, test, selected):
    """Fixed widths, validation choice and agreement of two or more widths."""
    masks = [smooth(test, k) > smooth(val, k).max() for k in WIDTHS]
    return [*masks, masks[WIDTHS.index(selected)], np.sum(masks, axis=0) >= 2]


def comparisons(studies):
    for index in (0, 1, 2, 3):
        summary = []
        for name, study in studies.items():
            val, test = study.validation[index], study.test[index]
            selected, quality = choose(study.simulated, val, index)
            runs = []
            masks = predictions(val, test, selected)
            for mask in masks:
                runs.append(
                    np.stack(
                        [
                            (mask * study.area).sum(1),
                            study.hit.sum(1),
                            (mask * study.hit).sum(1),
                        ],
                        1,
                    )
                )
            print(
                name,
                index,
                selected,
                quality.round(3),
                evaluate(study, masks[-2]).round(3),
                evaluate(study, masks[-1]).round(3),
                flush=True,
            )
            summary.append(np.stack(runs, 1))

        print(
            "all",
            index,
            *[a.round(3).tolist() for a in summarize(np.concatenate(summary))],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    studies = dict(collect(args.roots))
    for root in args.roots:
        print(root.name)
        report(studies[root.name])
        if args.memory:
            from . import site_swap_memory_check as memory

            memory.report(studies[root.name], memory.collect(root))
    comparisons(studies)
