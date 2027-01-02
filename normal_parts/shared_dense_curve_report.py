"""Review small warnings and empty trays with the same learned bend segmenter."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_curve as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_extension import outline, project, span
from .shared_dense_extension_report import collect
from .shared_dense_objects import objects
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def evaluate(root, seed, masks, out):
    test = sorted(root.glob("test/*/*.png"))
    healthy = sorted(root.glob("train/good/*.png"))[:96] + sorted(
        root.glob("validation/good/*.png")
    )
    prior = load_prior(f"shared_dense_cap_{root.name}_{seed}.txt.xz")
    x, index, mats = collect(healthy + test, masks)
    train = x[index < 96]
    typical = 4 * np.median(np.concatenate([objects(m)[1] for m in masks[:96]]))
    count = int(np.median(np.bincount(index[index < 96], minlength=96)))
    bounds = span(train)
    net = model.train(model.generate(train, bounds, seed), seed)
    fields = model.predict(net, x)
    mass = fields.sum((1, 2))
    dev = np.array([model.departure(im, bounds) for im in x])
    weighted = mass * np.minimum(dev, 1)
    normal = index < len(healthy)
    gaps = np.array([model.gap(im, bounds)[0] for im in x])
    max_gap = gaps[normal].max()
    yield f"{root.name} {seed} longest healthy gap {max_gap}"
    yield f"{root.name} {seed} bounds {bounds} count {count} area {typical:.1f} maxima {mass[normal].max():.3f} {dev[normal].max():.3f} {weighted[normal].max():.3f}"
    stats = {}
    saved = []
    shape = read(test[0]).shape[:2]
    for j, p in enumerate(test, len(healthy)):
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(
            ("prior", "network", "line", "trace", "half", "joint"), old
        )
        ids = np.flatnonzero(index == j)
        if len(ids) == count:
            for name, evidence in [
                ("network", mass),
                ("line", dev),
                ("joint", weighted),
            ]:
                q = model.select(
                    old,
                    mats[ids],
                    bounds,
                    mass[ids],
                    evidence[ids],
                    evidence[normal].max(),
                    typical,
                )
                if q is None:
                    continue
                k = ids[q]
                pred[name] = project(fields[k] > 0.7, mats[k], shape)
                if name == "joint":
                    pred["half"] = project(fields[k] > 0.5, mats[k], shape)
                    pred["trace"] = project(outline(x[k], bounds, True), mats[k], shape)
                    yield f"{root.name} {seed} {p.relative_to(root)} mass {mass[k]:.3f} departure {dev[k]:.3f} prior {old.sum()} new {pred[name].sum()}"
        pred["complete"] = pred["joint"]
        if len(ids) == count and not pred["joint"].any():
            k = ids[gaps[ids].argmax()]
            if gaps[k] > max_gap:
                pred["complete"] = project(model.gap_mask(x[k], bounds), mats[k], shape)
                yield f"{root.name} {seed} {p.relative_to(root)} gap {gaps[k]} pixels"
        saved.append(pred["complete"])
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
        out / f"shared_dense_curve_{root.name}_{seed}.txt.xz", "xt"
    ) as stream:
        write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
