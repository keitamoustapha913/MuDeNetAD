"""Review crowded warnings on the repeated-position route."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_resident as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def evaluate(root, seed, masks, save_to=None):
    test = sorted(root.glob("test/*/*.png"))
    held = len(masks) - len(test)
    prior = load_prior(f"shared_dense_repaint_{root.name}_{seed}.txt.xz")
    typical, template, groups = model.examples(masks[:96])
    nets = [model.fit(x, seed) for x in groups]
    patterns = model.bank(template)
    limit = max(model.solidity(b) for b in model.shapes(masks[:held]))
    yield f"{root.name} {seed} median {typical:.1f} solidity {limit:.5f}"
    stats = {}
    saved = []
    shape = read(test[0]).shape[:2]
    if tuple(x * 2 for x in masks.shape[1:]) != shape:
        raise ValueError("Unexpected mask shape")
    for p, m in zip(test, masks[held:], strict=True):
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(
            ("prior", "subtract", "raw", "solid", "scaled", "filled", "expanded"), old
        )
        extra = model.remainder(m, old, patterns, typical)
        if extra is not None:
            raw, scaled, solid = model.classify(extra, nets, limit)
            pred["subtract"] = model.outline(extra)
            if raw > 0:
                pred["raw"] = pred["subtract"]
            if solid:
                pred["solid"] = pred["subtract"]
            if scaled > 0:
                pred["scaled"] = pred["subtract"]
                pred["filled"] = model.outline(model.hull(extra))
                pred["expanded"] = (
                    cv.dilate(
                        pred["scaled"].astype("B"),
                        cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)),
                    )
                    > 0
                )
            yield f"{root.name} {seed} {p.relative_to(root)} raw {raw:.3f} scaled {scaled:.3f} solidity {model.solidity(extra):.3f}"
        saved.append(pred["expanded"])
        label = p.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, p, shape)
        )
        for name, out in pred.items():
            stats.setdefault(name, []).append(
                (label, int((truth & out).sum()), int(truth.sum()), int(out.sum()))
            )
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"
    if save_to is not None:
        with lzma.open(
            save_to / f"shared_dense_resident_{root.name}_{seed}.txt.xz", "xt"
        ) as stream:
            write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
