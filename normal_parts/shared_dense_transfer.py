"""Hold out each inspection collection before learning synthetic damage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_damage import adapt, fit, sample_crops
from .shared_surface_shading import inputs
from .shared_surface_shapes import cavity, slit


def sources(roots, target, seed):
    if target not in roots or len({r.resolve() for r in roots}) != len(roots):
        raise ValueError("Expected distinct collections including the target")
    images = (
        read(path)
        for root in roots
        if root != target
        for path in sorted(root.glob("train/good/*.png"))[:96]
    )
    return fit(sample_crops(images, seed), seed)


@torch.no_grad()
def dense(model, images):
    return np.concatenate(
        [
            model(inputs(images[i : i + 12]))[:, 0].numpy()
            for i in range(0, len(images), 12)
        ]
    )


def outline(field, limit, shape):
    """Keep connected regions of positive scores containing a calibrated peak."""
    peak = field > max(0.0, limit)
    if not peak.any():
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents((field > 0).astype("B"))
    selected = np.isin(labels, np.unique(labels[peak]))
    return (
        cv.resize(selected.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


def metrics(fields, truth, limit):
    peaks, hits, alarm, area, found, total = 0, 0, 0, 0, 0, 0
    avg = []
    for field, t in zip(fields, truth, strict=True):
        pred = outline(field, limit, t.shape)
        if not t.any():
            alarm += int(pred.any())
        else:
            y, x = np.unravel_index(field.argmax(), field.shape)
            peaks += int(
                t[
                    int(y * t.shape[0] / field.shape[0]),
                    int(x * t.shape[1] / field.shape[1]),
                ]
            )
            correct = int((pred & t).sum())
            hits += int(correct > 0)
            found += correct
            total += int(t.sum())
            avg.append(200 * correct / (t.sum() + pred.sum()))
        area += int(pred.sum())
    return f"peaks {peaks} hits {hits} alarms {alarm} mean {np.mean(avg):.3f} pooled {200 * found / (total + area):.3f}"


def evaluate(root, model, seed):
    paths = sorted(root.glob("train/good/*.png"))
    train = [read(p) for p in paths[:96]]
    target = sample_crops(train, seed)
    tuned = adapt(model, target, seed)
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    calibration = sample_crops(valid, 128)
    extra = sample_crops((read(p) for p in paths[96:160]), 128)
    if len(extra) != 256:
        raise ValueError("Need at least 160 healthy training images")
    frames = [cv.resize(im, (160, 128), interpolation=cv.INTER_AREA) for im in valid]
    test = []
    truth = []
    for p in sorted(root.glob("test/*/*.png")):
        label = p.parent.name
        if label not in ("good", "structural_anomalies"):
            continue
        im = read(p)
        test.append(cv.resize(im, (160, 128), interpolation=cv.INTER_AREA))
        truth.append(
            np.zeros(im.shape[:2], bool)
            if label == "good"
            else load_mask(root, label, p, im.shape[:2])
        )
    for name, net in [("frozen", model), ("adapted", tuned)]:
        prefix = f"{root.name} {seed} {name}"
        limit = dense(net, calibration).max()
        clean = dense(net, extra)
        for simulate in (slit, cavity):
            rng = np.random.default_rng(128)
            edited, masks = zip(*(simulate(im, rng) for im in extra), strict=True)
            fields = np.concatenate([clean, dense(net, edited)])
            labels = [np.zeros((80, 80), bool)] * len(extra) + [m > 0 for m in masks]
            yield f"{prefix} {simulate.__name__} {metrics(fields, labels, limit)}"
        limit = dense(net, frames).max()
        yield f"{prefix} real {metrics(dense(net, test), truth, limit)}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    for target in roots:
        for seed in (42, 7):
            for line in evaluate(target, sources(roots, target, seed), seed):
                print(line, flush=True)
