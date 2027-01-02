"""Measure fine texture evidence on all collections and review available masks."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_fleck as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def collect(root):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    if len(train) != 96 or not valid:
        raise ValueError("Need 96 training images and separate validation images")
    images = list(map(read, train))
    limit = max(
        model.region(model.field(im))[1] for im in images + list(map(read, valid))
    )
    return model.examples(images), limit


def report(root, seed, stats):
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"


def evaluate(root, limit, models, out):
    archives = {}
    for seed in models:
        path = Path(f"shared_dense_fragment_pose_{root.name}_{seed}.txt.xz")
        if path.exists():
            archives[seed] = load_prior(path)
    yield f"{root.name} healthy maximum {limit:.3f}"
    stats = {s: {} for s in models}
    saved = {s: [] for s in archives}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        mask, mass = model.region(model.field(im))
        blank = np.zeros_like(mask)
        active = mass > 2 * limit
        direct = model.direct(im, mask) if active else blank
        label = p.parent.name
        truth = blank if label == "good" else load_mask(root, label, p, mask.shape)
        if active:
            yield f"{root.name} {p.relative_to(root)} mass {mass:.3f} area {mask.sum()}"
        for seed, net in models.items():
            neural = model.refine(net, im, mask) if active else blank
            union = neural | direct
            preds = {"alone": union}
            if seed in archives:
                old = unpack(
                    archives[seed][root.name, seed, p.relative_to(root).as_posix()],
                    mask.shape,
                )
                preds["prior"] = old
                preds["calibrated"] = mask if mass > limit else old
                preds["coarse"] = mask if active else old
                preds["direct"] = direct if active else old
                preds["neural"] = neural if active else old
                preds["joint"] = union if active else old
                saved[seed].append(preds["joint"])
            for name, m in preds.items():
                stats[seed].setdefault(name, []).append(
                    (label, int((truth & m).sum()), int(truth.sum()), int(m.sum()))
                )
    for seed in models:
        yield from report(root, seed, stats[seed])
        if seed in archives:
            with lzma.open(
                out / f"shared_dense_fleck_{root.name}_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, saved[seed], stream)


def study(roots, out):
    parts = [collect(root) for root in roots]
    rows = np.concatenate([x for x, _ in parts])
    models = {s: model.fit(rows, s) for s in (42, 7)}
    for root, (_, limit) in zip(roots, parts, strict=True):
        yield from evaluate(root, limit, models, out)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    if len(roots) < 2 or len({p.resolve() for p in roots}) != len(roots):
        raise ValueError("Supply distinct product collections")
    for line in study(roots, Path(sys.argv[1])):
        print(line, flush=True)
