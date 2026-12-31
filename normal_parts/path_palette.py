"""Discover weak path labels from how colors vary across normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import path_gap
from . import path_student as student
from . import straight_detail as surface
from .logical_scan_check import count
from .paired_links import GROUPS, orientation, read, thumbnail


def codes(patch):
    z = patch.astype(np.int32) // 32
    return z[:, :, 0] * 64 + z[:, :, 1] * 8 + z[:, :, 2]


def histogram(ids):
    return np.bincount(ids.ravel(), minlength=512) / ids.shape[1]


def palette(crops):
    return np.mean([histogram(codes(patch)) for _, patch in crops], 0)


def discover(crop, prior):
    if crop is None:
        return None
    start, p = crop
    ids = codes(p)
    h = histogram(ids)
    weight = np.maximum(h - prior, 0) ** 2 / (h + prior + 0.01)
    z = cv.blur(weight[ids], (19, 3))
    if z.max() <= 0:
        return None
    pos = z.argmax(0)
    color = np.median(p[pos, np.arange(len(pos))], 0)
    distance = np.linalg.norm(p.astype("f") - color, axis=-1)
    scale = np.median(distance) / 3
    if scale <= 0:
        return None
    affinity = cv.blur(np.exp(-((distance / scale) ** 2)), (9, 1))
    peak = affinity.argmax(0)
    width = np.median((affinity > affinity.max(0) * 0.5).sum(0))
    rows = np.arange(len(p))[:, None]
    w = affinity * (abs(rows - peak) <= width)
    y = (w * rows).sum(0) / w.sum(0).clip(1e-8)
    valid = abs(y - np.median(y)) < max(width * 3, len(y) * 0.1)
    thickness = float(np.median((affinity > 0.2).sum(0)))
    if valid.sum() < 2 or not 0 < thickness < len(p) / 2:
        return None
    y = np.interp(np.arange(len(y)), np.where(valid)[0], y[valid])
    cols = np.arange(2 * len(y))
    return (
        cols + 2 * start,
        np.interp(cols, np.arange(len(y)) * 2 + 0.5, 2 * y + 0.5),
        thickness * 2,
    )


def targets(images, *, cropper=None):
    cropper = student.crop if cropper is None else cropper
    crops = {g: [cropper(im) for im in images[g]] for g in ("train", "validation")}
    if any(c is None for group in crops.values() for c in group):
        return None
    prior = palette(crops["train"])
    labels = {g: [discover(c, prior) for c in group] for g, group in crops.items()}
    if any(p is None for group in labels.values() for p in group):
        return None
    return prior, labels


def fit(images, labels, seed):
    width = float(np.median([p[2] for p in labels["train"]]))
    radius = max(1, round(width * 0.4))
    net = student.train(images["train"], labels["train"], seed)
    examples = {
        g: [
            surface.sample(im, p, radius)
            for im, p in zip(images[g], labels[g], strict=True)
        ]
        for g in labels
    }
    detector = surface.fit(examples["train"], examples["validation"], seed)
    return net, detector, width


def controls(images, prior, labels, *, cropper=None):
    cropper = student.crop if cropper is None else cropper
    errors = []
    for im, ref in zip(images["validation"], labels["validation"], strict=True):
        patch = cropper(im)
        raw = discover(patch, np.zeros_like(prior))
        errors.append(None if raw is None else float(abs(raw[1] - ref[1]).mean()))
    return errors


def calibrate(images, labels, models, *, cropper=None):
    cropper = student.crop if cropper is None else cropper
    net, detector, width = models
    radius = max(1, round(width * 0.4))
    detector.limits = np.ones(4)
    floor = 1.0
    errors = []
    for g in ("train", "validation"):
        for im, ref in zip(images[g], labels[g], strict=True):
            start, patch = cropper(im)
            y, score = student.evidence(net, patch, True, 0.65)
            floor = min(floor, float(score.min()))
            cols = np.arange(2 * len(y))
            path = (
                cols + 2 * start,
                np.interp(cols, np.arange(len(y)) * 2 + 0.5, 2 * y + 0.5),
                width,
            )
            detector.calibrate([surface.sample(im, path, radius)])
            if g == "validation":
                errors.append(float(abs(path[1] - ref[1]).mean()))
    return floor, errors


def evaluate(root, turns, images, prior, labels, models, *, cropper=None):
    cropper = student.crop if cropper is None else cropper
    runs = {}
    for seed, model in models.items():
        net, detector, width = model
        radius = max(1, round(width * 0.4))
        direct = detector.limits.copy()
        floor, errors = calibrate(images, labels, model, cropper=cropper)
        limits = detector.limits.copy()
        rec = {
            "width": width,
            "floor": floor,
            "errors": errors,
            "limits": [direct.tolist(), limits.tolist()],
            "images": {},
        }
        for g in GROUPS:
            files = sorted((root / "test" / g).glob("*.png"))
            for file, im in zip(files, images[g], strict=True):
                crop = cropper(im)
                if crop is None:
                    continue
                paths = [
                    discover(crop, prior),
                    student.decode(net, *crop, width, True, 0.65, floor),
                ]
                outputs = []
                for path, limit in zip(paths, (direct, limits), strict=True):
                    detector.limits = limit
                    outputs.append(
                        None
                        if path is None
                        else surface.proposals(
                            detector,
                            surface.sample(im, path, radius),
                            path,
                            im.shape[:2],
                        )
                    )
                if not any(outputs):
                    continue
                shape = im.shape[:2][::-1] if turns else im.shape[:2]
                truth = (
                    np.zeros(shape, bool)
                    if g == "good"
                    else load_mask(root, g, file, shape)
                )
                options = [
                    None
                    if row is None
                    else [row[0], count(np.rot90(row[1][1], -turns), truth)[1:]]
                    for row in outputs
                ]
                rec["images"][g + "/" + file.stem] = [int(truth.sum()), options]
        runs[str(seed)] = rec
    return {
        "turns": turns,
        "runs": runs,
        "raw_errors": controls(images, prior, labels, cropper=cropper),
    }


def normal_data(root):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    return prepare(train, valid)


def prepare(train, valid):
    found = orientation(np.stack([thumbnail(im) for im in train]))
    if found is None:
        return None
    turns, _ = found
    images = {
        "train": [np.rot90(im, turns) for im in train],
        "validation": [np.rot90(im, turns) for im in valid],
    }
    result = targets(images)
    if result is None:
        return None
    prior, labels = result
    return turns, images, prior, labels


def learn(root, seed):
    """Fit on healthy folders only. Input masks must precede all path stages."""
    return fit_path(normal_data(root), seed)


def fit_path(data, seed, *, gaps=False):
    if data is None:
        return None
    turns, images, _, labels = data
    model = fit(images, labels, seed)
    floor, _ = calibrate(images, labels, model)
    net, detector, width = model

    gap = path_gap.Gap.fit(data, net, width, seed) if gaps else None

    def predict(image, previous):
        if gap is not None and previous.any():
            return gap.revise(image, previous)
        return student.localize(image, previous, net, detector, width, floor, turns)

    return predict


def collect(root):
    data = normal_data(root)
    if data is None:
        return None
    turns, images, prior, labels = data
    models = {seed: fit(images, labels, seed) for seed in (42, 7)}
    for g in GROUPS:
        images[g] = [
            np.rot90(read(f), turns) for f in sorted((root / "test" / g).glob("*.png"))
        ]
    return evaluate(root, turns, images, prior, labels, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: collect(r) for r in args.roots}, allow_nan=False))
