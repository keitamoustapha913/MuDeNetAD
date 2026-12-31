"""Recount surplus outlines with cross-section networks and controlled negatives."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_sets
from . import pose_shortfall as ps
from . import pose_support as support
from .length_continuity import prepare_sample
from .pose_exchange import Revision
from .pose_surplus import Surplus, evidence


@torch.no_grad()
def validation(model, samples):
    x, y = support.erase(samples)
    if model.mode != "raw":
        x = support.detail(x)
    scores = {}
    for seed, net in model.nets.items():
        pred = net(x)[:, 0].sigmoid()
        clean, blurred = pred.chunk(2)
        truth = samples[1]
        scores[seed] = [
            float((2 * (clean * truth).sum(1) / (clean.sum(1) + truth.sum(1))).mean()),
            float(blurred.mean()),
            float(2 * (pred * y).sum() / (pred.sum() + y.sum())),
        ]
    return scores


def measure(root, *, adaptive=False):
    train = [ps.read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    data = prepare_sample(train, paired=False)
    if data is None:
        return None
    valid = [ps.read(p) for p in sorted(root.glob("validation/good/*.png"))]
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        return None
    revision = Revision.fit(data, trained, valid=valid)
    detector = Surplus.fit(revision, trained[2] + trained[3])
    held = support.examples(
        (valid, [extent_sets.proposals(im, min_ratio=1.65) for im in valid], *data[2:]),
        revision.model.inventory,
        seed=7,
    )
    candidates = []
    for group in ps.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = ps.read(path)
            row = revision.observe(image)
            hit = evidence(detector.expected, row)
            if hit is not None and hit[1] > detector.limit:
                candidates.append((group, path, image, row))
    report = {}
    for mode in ("adaptive",) if adaptive else ("raw", "detail", "erase"):
        if adaptive:
            model = support.Support.select(revision, data, valid, trained[3])
        else:
            model = support.Support.learn(revision, data, valid, trained[3], mode=mode)
        detector.support = model
        results = {}
        for group, path, image, row in candidates:
            masks = detector.candidates(image, row)
            if not masks:
                continue
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            results[group + "/" + path.stem] = {
                str(s): ps.count(m, truth) for s, m in masks.items()
            }
        report[mode] = {
            "scores": validation(model, held)
            if model is not None and held is not None
            else None,
            "images": results,
        }
        if adaptive:
            report[mode]["selected"] = model.mode if model else "contours"
            report[mode]["errors"] = model.errors if model else {}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, adaptive=args.adaptive) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
