"""Locate candidate loss and compare learned body completion with an average."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_pigment_report import recount
from .shared_site_body import proposals, train
from .shared_site_completion import fit
from .shared_site_completion_report import dataset
from .shared_site_edits_report import evaluate as site_evaluation
from .shared_texture_consistency_report import add


def warp(mask, item, shape):
    return cv.warpAffine(mask, item[-1], shape[::-1], flags=cv.INTER_NEAREST) > 0


def audit(values, items, truth):
    best = {}
    for name, (_, masks) in values.items():
        scores = []
        for mask, item in zip(masks, items, strict=True):
            if not mask.any():
                continue
            output = warp(mask, item, truth.shape)
            scores.append(200 * (truth & output).sum() / (truth.sum() + output.sum()))
        best[name] = max(scores, default=0.0)
    return best


def positions(root):
    sites = {}

    def collect(seed, path, mask):
        sites[seed, path] = np.packbits(mask)

    with redirect_stdout(io.StringIO()):
        site_evaluation(root, False, True, "fine", "all", collect=collect)
    return sites


def evaluate(root):
    group = dataset(root)
    if group is None:
        return
    data, calibration, tests, _ = group
    sites = positions(root)
    paths = sorted(root.glob("test/*/*.png"))
    for seed in (42, 7):
        model = train(data, seed)
        exterior = fit(data, seed)
        methods = ("previous", "average", "repair")
        limits = {name: -np.inf for name in methods}
        for items in calibration:
            values = proposals(model, exterior, items)
            for name in methods:
                limits[name] = max(limits[name], values[name][0].max())
        rows = {}
        best = []
        for path, (label, truth, items) in zip(paths, tests, strict=True):
            values = proposals(model, exterior, items) if items else {}
            preds = {}
            for name in methods:
                output = np.zeros_like(truth)
                passed = False
                if items:
                    scores, masks = values[name]
                    idx = scores.argmax()
                    output = warp(masks[idx], items[idx], truth.shape)
                    passed = scores[idx] > limits[name]
                preds[name + "_raw"] = output
                preds[name] = output if passed else np.zeros_like(truth)
            for name in methods[1:]:
                preds[name + "_union"] = preds["previous"] | preds[name]
            site = (
                np.unpackbits(sites[seed, path], count=truth.size)
                .reshape(truth.shape)
                .astype(bool)
            )
            preds["site"] = site
            for name in methods[1:]:
                extra = preds[name + "_union"]
                preds[name + "_fill"] = site if site.any() else extra
                preds[name + "_add"] = site | extra
            add(rows, label, truth, preds)
            if label == "structural_anomalies":
                best.append(audit(values, items, truth))
        for name in ("region", "expected", *methods):
            scores = np.array([b.get(name, 0) for b in best])
            old = np.array([b.get("previous", 0) for b in best])
            print(
                root.name,
                seed,
                "bound",
                name,
                int((scores > 0).sum()),
                int(((scores > 0) & (old == 0)).sum()),
                f"{scores.mean():.3f}",
                f"{np.maximum(scores, old).mean():.3f}",
                flush=True,
            )
        for name, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            print(root.name, seed, name, recount(group), f"{avg:.3f}", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
