"""Measure whether a clipped component matches a normal part better than an intact one."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_fragment_pose as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def gray(p):
    return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)


def rank(masks, bank):
    rows = []
    for m in masks:
        rows.extend(model.observations(m))
    x = np.stack([a.ravel() for a, _ in rows])
    return max(model.matches(a, bank)[1].max() for a in np.array_split(x, 12))


def evaluate(root, seed, masks, out):
    test = sorted(root.glob("test/*/*.png"))
    train = sorted(root.glob("train/good/*.png"))[:96]
    h = len(masks) - len(test)
    prior = load_prior(f"shared_dense_extension_{root.name}_{seed}.txt.xz")
    typical, t, full, net = model.learn(masks[:96], map(gray, train), seed)
    bank, desc = model.dictionary(t)
    limit = rank(masks[:h], bank)
    threshold = max(0.1, limit)
    count = int(np.median([len(list(model.observations(m))) for m in masks[:96]]))
    yield f"{root.name} {seed} training and validation maximum {limit:.5f} count {count} threshold {threshold:.5f}"
    stats = {}
    saved = []
    shape = read(test[0]).shape[:2]
    for p, m in zip(test, masks[h:], strict=True):
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(
            ("prior", "calibrated", "shape", "brightness", "neural", "joint", "body"),
            old,
        )
        rows = list(model.observations(m))
        if len(rows) == count and old.sum() <= 4 * typical:
            x = np.stack([a.ravel() for a, _ in rows])
            scores, gain = model.matches(x, bank)
            j = gain.argmax()
            if gain[j] > limit:
                center = rows[j][1]
                keys = model.choices(scores[j], desc, center, gray(p), net)
                pred["calibrated"] = model.project(full, center, desc[keys[-1]], shape)
                if gain[j] > threshold:
                    for name, k in zip(
                        ("shape", "brightness", "neural", "joint"), keys, strict=True
                    ):
                        pred[name] = model.project(full, center, desc[k], shape)
                    pred["body"] = model.project(t, center, desc[keys[-1]], shape)
                yield f"{root.name} {seed} {p.relative_to(root)} gain {gain[j]:.5f} sides {' '.join(str(desc[k][2]) for k in keys)}"
        saved.append(pred["joint"])
        label = p.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, p, shape)
        )
        for name, f in pred.items():
            stats.setdefault(name, []).append(
                (label, int((truth & f).sum()), int(truth.sum()), int(f.sum()))
            )
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"
    with lzma.open(
        out / f"shared_dense_fragment_pose_{root.name}_{seed}.txt.xz", "xt"
    ) as stream:
        write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
