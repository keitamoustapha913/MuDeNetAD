"""Audit material-specific proposals and independent simulated inserts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .material_insert import Insert, candidate
from .role_vacancy_check import GROUPS


def controls(model, valid, *, thin=False):
    rng = np.random.default_rng(6301 if thin else 2027)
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
    result = {}
    lengths = (36, 44, 52) if thin else (40, 60)
    for length in lengths:
        scores = []
        for im in valid:
            y, x = centers[rng.integers(len(centers))]
            angle = rng.uniform(0, np.pi)
            end = np.rint(length / 2 * np.array([np.cos(angle), np.sin(angle)])).astype(
                int
            )
            truth = np.zeros(model.area.shape, "B")
            cv.line(
                truth, tuple([x, y] - end), tuple([x, y] + end), 1, 2 if thin else 3
            )
            alpha = cv.GaussianBlur(truth.astype("f"), (5, 5), 0.65 if thin else 0.85)[
                ..., None
            ]
            color = np.percentile(im[model.area], 8 if thin else 10, axis=0)
            edited = np.rint((1 - alpha) * im + alpha * color).astype("B")
            mask = model.propose(edited)
            scores.append(
                0
                if mask is None
                else float(200 * (mask & truth).sum() / (mask.sum() + truth.sum()))
            )
        result[str(length)] = [
            len(scores),
            int(np.count_nonzero(scores)),
            float(np.mean(scores)),
        ]
    return result


def measure(root, seeds, learned=True, thin=False):
    train, valid = [load_normals(root / g / "good") for g in ("train", "validation")]
    models = [Insert.fit(train, valid, seed, learned=learned) for seed in seeds]
    if models[0] is None:
        return [None] * len(seeds)
    reports = [
        {
            "channel": m.channel,
            "limit": m.limit,
            "controls": controls(m, valid),
            "proposals": {},
        }
        for m in models
    ]
    for m, report in zip(models, reports, strict=True):
        if m.context is not None:
            report["short_limits"] = [m.context.contrast, m.context.confidence]
            report["healthy_short_candidates"] = []
    if thin:
        healthy = load_normals(root / "test" / "good")
        for m, report in zip(models, reports, strict=True):
            report["thin_controls"] = controls(m, healthy, thin=True)
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            for m, report in zip(models, reports, strict=True):
                if group == "good" and m.context is not None:
                    hit = candidate(im, m.area, m.channel, short=True)
                    if hit and hit[0] > m.context.contrast:
                        report["healthy_short_candidates"].append(path.stem)
                mask = m.propose(im)
                if mask is None:
                    continue
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                report["proposals"][group + "/" + path.stem] = count(mask, truth)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--without-insert-context", action="store_true")
    parser.add_argument(
        "--thin",
        action="store_true",
        help="Also simulate thinner inserts on healthy test photos",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    results = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in zip(
            results,
            measure(root, list(results), not args.without_insert_context, args.thin),
            strict=True,
        ):
            results[seed][root.name] = record
    print(json.dumps(results, allow_nan=False))
