"""Measure simulated pairs and audit all real proposals."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .material_marks import BASE_CANDIDATES, Marks, best_pair, scan
from .role_vacancy_check import GROUPS


def controls(model, valid, *, extended=False):
    centers = np.argwhere(
        cv.erode(
            model.area.astype("B"),
            np.ones((71, 71), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return None
    results = {}
    kinds = ("single", "random", "triple") if extended else ("aligned", "perpendicular")
    for kind in kinds:
        rng = np.random.default_rng(285 if not extended else 1912)
        complete = 0
        scores = []
        for im in valid:
            center = centers[rng.integers(len(centers))][::-1]
            a = rng.uniform(0, np.pi)
            d = np.array([np.cos(a), np.sin(a)])
            truth = np.zeros(model.area.shape, "B")
            positions = {"single": (0,), "triple": (-1, 0, 1)}.get(kind, (-1, 1))
            for k in positions:
                p = center + k * 20 * d
                delta = 8 * (
                    d if k < 0 or kind == "aligned" else np.array([-d[1], d[0]])
                )
                if extended:
                    angle = rng.uniform(0, np.pi)
                    delta = 7 * np.array([np.cos(angle), np.sin(angle)])
                cv.line(
                    truth,
                    tuple(np.rint(p - delta).astype(int)),
                    tuple(np.rint(p + delta).astype(int)),
                    1,
                    4,
                )
            alpha = cv.GaussianBlur(truth.astype("f"), (7, 7), 1.25)[:, :, None]
            edited = np.rint((1 - alpha) * im + alpha * rng.uniform(50, 90)).astype("B")
            mask = model.propose(edited)
            if extended and mask is not None:
                n, ids = cv.connectedComponents(truth)
                complete += int(
                    n == len(positions) + 1
                    and np.all(np.bincount(ids[mask], minlength=n)[1:] > 0)
                )
            scores.append(
                0
                if mask is None
                else float(200 * (truth & mask).sum() / (truth.sum() + mask.sum()))
            )
        results[kind] = [
            len(scores),
            int(np.count_nonzero(scores)),
            float(np.mean(scores)),
        ]
        if extended:
            results[kind].append(complete)
    return results


def arc_edits(area, images, *, seed=815):
    """Use short curved marks to test a shape absent from stroke training."""
    rng = np.random.default_rng(seed)
    yx = np.argwhere(cv.erode(area.astype("B"), np.ones((51, 51), "B")))
    if not len(yx):
        return
    for im in images:
        center = yx[rng.integers(len(yx))][::-1]
        path = cv.ellipse2Poly(
            tuple(center), (12, 12), int(rng.integers(360)), 0, 90, 5
        )
        t = np.zeros(area.shape, "B")
        cv.polylines(t, [path], False, 1, 3)
        a = cv.GaussianBlur(t.astype("f"), (7, 7), 1.0)[..., None]
        yield np.rint(im * (1 - a) + rng.uniform(40, 100) * a).astype("B"), t


def arc_check(model, edits):
    scores = []
    for im, t in edits:
        p = model.propose(im)
        scores.append(0 if p is None else 200 * (p & t).sum() / (p.sum() + t.sum()))
    return (
        [len(scores), int(np.count_nonzero(scores)), float(np.mean(scores))]
        if scores
        else None
    )


def measure(
    root,
    seed,
    train,
    valid,
    aligned=False,
    mine=True,
    wide=True,
    arcs=False,
    refine=False,
    revisit=False,
):
    model = Marks.fit(
        train,
        valid,
        seed,
        aligned=aligned,
        mine=mine,
        wide=wide,
        refine=refine,
        revisit=revisit,
    )
    if model is None:
        return None
    proposals = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            mask = model.propose(im)
            if mask is None:
                continue
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            proposals[group + "/" + path.stem] = count(mask, truth)
    result = {
        "channels": [model.hi, model.lo],
        "limit": model.limit,
        "controls": controls(model, valid),
        "proposals": proposals,
    }

    if not aligned:
        result["rank_limits"] = model.rank_limits
        if model.fallback is not None:
            result["mined_limits"] = model.fallback[1]
        # Compare the same trained weights on identical photo edits.
        previous = max(
            0.5,
            max(
                best_pair(scan(im, model.area, model.hi, model.lo), model.net)[0]
                for group in (train, valid)
                for im in group
            ),
        )
        baseline = replace(
            model, rank_limits=None, limit=previous, candidates=BASE_CANDIDATES
        )
        healthy = load_normals(root / "test" / "good")
        result["extra_aligned_rule"] = controls(baseline, healthy, extended=True)
        result["extra_count_rule"] = controls(
            replace(model, fallback=None), healthy, extended=True
        )
        if model.fallback is not None:
            result["extra_mined"] = controls(model, healthy, extended=True)
    if model.refiner is not None:
        result["outline_limit"] = model.refiner[1]
    if arcs:
        images = load_normals(root / "test" / "good")
        result["arcs"] = arc_check(model, arc_edits(model.area, images))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--aligned-marks", action="store_true")
    parser.add_argument("--without-mark-mining", action="store_true")
    parser.add_argument("--without-wide-marks", action="store_true")
    parser.add_argument(
        "--arcs",
        action="store_true",
        help="Include curved synthetic marks on healthy test photos",
    )
    parser.add_argument("--refine", action="store_true")
    parser.add_argument(
        "--revisit",
        action="store_true",
        help="Refine and reconsider positive candidates after an alarm",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        train, valid = [
            load_normals(root / g / "good") for g in ("train", "validation")
        ]
        for seed, record in results.items():
            record[root.name] = measure(
                root,
                seed,
                train,
                valid,
                args.aligned_marks,
                not args.without_mark_mining,
                not args.without_wide_marks,
                args.arcs,
                args.refine or args.revisit,
                args.revisit,
            )
    print(json.dumps(results, allow_nan=False))
