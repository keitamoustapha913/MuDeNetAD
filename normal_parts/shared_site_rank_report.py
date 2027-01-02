"""Separate candidate coverage, ordering and alarm calibration."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_pigment_report import recount
from .shared_site_completion import fit, project
from .shared_site_completion_report import dataset
from .shared_site_rank import rank, train
from .shared_texture_consistency_report import add


def candidates(region, items, near, expected, shape):
    results = []
    for i, item in enumerate(items):
        _, mask, matrix = project(
            region, [item], near[i : i + 1], expected[i : i + 1], np.ones(1)
        )
        results.append(
            cv.warpAffine(mask, matrix, shape[::-1], flags=cv.INTER_NEAREST) > 0
        )
    return results


def overlap_rank(scores, overlaps):
    order = np.argsort(-scores, kind="stable")
    found = np.flatnonzero(overlaps[order])
    return int(found[0] + 1) if found.size else 0


def evaluate(root):
    group = dataset(root)
    if group is None:
        return
    data, calibration, tests, _ = group
    for seed in (42, 7):
        model = fit(data, seed)
        nets = {
            "learned": train(model, data, seed),
            "guided": train(model, data, seed, guided=True),
        }
        reference = [rank(model, nets, g)[2] for g in calibration]
        limits = {k: max(row[k].max() for row in reference) for k in reference[0]}
        rows = {}
        ranks = {k: [] for k in limits}
        oracle = []
        for label, truth, items in tests:
            preds = {}
            empty = np.zeros_like(truth)
            if items:
                near, expected, methods = rank(model, nets, items)
                outputs = candidates(model[1], items, near, expected, truth.shape)
            else:
                methods = {k: np.array([]) for k in limits}
                outputs = []
            for name, scores in methods.items():
                best = int(scores.argmax()) if scores.size else None
                preds[name + "_raw"] = outputs[best] if best is not None else empty
                preds[name] = (
                    outputs[best]
                    if best is not None and scores[best] > limits[name]
                    else empty
                )
            add(rows, label, truth, preds)
            if label == "structural_anomalies":
                hits = np.array([(truth & output).sum() for output in outputs])
                oracle.append(
                    max(
                        (
                            200 * h / (truth.sum() + out.sum())
                            for h, out in zip(hits, outputs, strict=True)
                        ),
                        default=0,
                    )
                )
                for name, scores in methods.items():
                    ranks[name].append(overlap_rank(scores, hits))
        for name, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            print(root.name, seed, name, recount(group), f"{avg:.3f}", flush=True)
        for name, values in ranks.items():
            print(
                root.name,
                seed,
                name,
                "rank",
                *(sum(0 < v <= k for v in values) for k in (1, 3, 5)),
                sum(v > 0 for v in values),
                f"{np.mean(oracle):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
