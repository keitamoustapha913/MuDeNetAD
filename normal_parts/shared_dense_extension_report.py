"""Evaluate neural extension checks after recurring-position discovery."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_extension as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def collect(paths, masks):
    crops, indices, transforms = [], [], []
    for j, (p, m) in enumerate(zip(paths, masks, strict=True)):
        gray = cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)
        if gray.shape != tuple(2 * k for k in m.shape):
            raise ValueError("Expected half-resolution foreground")
        for a in model.poses(m):
            crops.append(cv.warpAffine(gray, a, (88, 49)))
            indices.append(j)
            transforms.append(a)
    return np.stack(crops), np.array(indices), np.stack(transforms)


def evaluate(root, seed, masks, out):
    test = sorted(root.glob("test/*/*.png"))
    healthy = sorted(root.glob("train/good/*.png"))[:96] + sorted(
        root.glob("validation/good/*.png")
    )
    prior = load_prior(f"shared_dense_resident_{root.name}_{seed}.txt.xz")
    x, index, mats = collect(healthy + test, masks)
    train = x[index < 96]
    bounds = model.span(train)
    net = model.fit(train, bounds, seed)
    single, robust, bent = model.scores(net, x, bounds)
    normal = index < len(healthy)
    t = robust[normal].max()
    raw = single[normal].max()
    yield f"{root.name} {seed} span {bounds} single {raw:.3f} robust {t:.3f}"
    stats = {}
    saved = []
    shape = read(test[0]).shape[:2]
    for j, p in enumerate(test, len(healthy)):
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(("prior", "single", "robust", "straight", "trace"), old)
        ids = np.flatnonzero(index == j)
        if len(ids) and not old.any():
            for name, score, threshold in [
                ("single", single, raw),
                ("robust", robust, t),
                ("straight", robust, max(t, 4)),
                ("trace", robust, max(t, 4)),
            ]:
                k = ids[score[ids].argmax()]
                if score[k] > threshold:
                    mask = model.outline(x[k], bounds, bent[k], name != "straight")
                    pred[name] = model.project(mask, mats[k], shape)
        saved.append(pred["trace"])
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
        if not old.any() and saved[-1].any():
            yield f"{root.name} {seed} {p.relative_to(root)} overlap {int((truth & saved[-1]).sum())} predicted {int(saved[-1].sum())} actual {int(truth.sum())}"
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"
    with lzma.open(
        out / f"shared_dense_extension_{root.name}_{seed}.txt.xz", "xt"
    ) as stream:
        write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
