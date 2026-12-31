"""Learn translucent changes on discovered items and calibrate their boundaries."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import item_detail as items
from . import site_film as film
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

PAIRS = ((42, 7), (13, 31))


def field(nets, bank):
    return sum(film.film_scores(net, bank) for net in nets) / len(nets)


def project(scores, frame, shape, threshold):
    # A score cell spans two pixels of a 96-pixel crop. Its center in
    # the 64-pixel reference frame is (2*u + 0.5) * 2/3.
    positive = (scores > threshold).astype("B")
    n, labels, stats, _ = cv.connectedComponentsWithStats(positive)
    if n == 1:
        return np.zeros(shape, bool)
    winner = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    transform = frame.copy()
    transform[:, 2] += frame[:, :2].sum(1) / 3
    transform[:, :2] *= 4 / 3
    return (
        cv.warpAffine(
            np.uint8(labels == winner), transform, shape[::-1], flags=cv.INTER_NEAREST
        )
        > 0
    )


def boundary(scores, targets):
    # Maximize the mean Dice of the simulated inserts over a common logit threshold.
    levels = np.arange(-6, 6.01, 0.25)
    y = targets >= 0.5
    totals = y.sum((1, 2))
    quality = []
    for level in levels:
        masks = scores > level
        hits = (masks & y).sum((1, 2))
        quality.append(np.mean(2 * hits / (totals + masks.sum((1, 2))).clip(min=1)))
    return float(levels[np.argmax(quality)])


def support(bank, group):
    values = np.stack([items.sets.channels(im)[group.channel] for im in bank])
    foreground = (values > group.level) == group.bright
    center = foreground[:, 24:72, 24:72].mean((1, 2))
    weight = foreground.reshape(-1, 48, 2, 48, 2).mean((2, 4)) * 2 - 1
    return center, weight


def evidence(nets, bank, group):
    center, weight = support(bank, group)
    scores = np.stack([field(pair, bank) for pair in nets], axis=1)
    raw = film.mass(scores)
    signed = (scores.clip(min=0) * weight[:, None]).sum((2, 3))
    return center, raw, signed, scores.mean(1)


def calibrate(nets, train, val, group):
    a = evidence(nets, train, group)
    b = evidence(nets, val, group)
    limits = [
        np.maximum(x.max(0), y.max(0)) for x, y in zip(a[1:3], b[1:3], strict=True)
    ]
    rng = np.random.default_rng(42)
    edited, targets = zip(*(film.overlay(im, rng) for im in val), strict=True)
    scores = field([net for pair in nets for net in pair], np.stack(edited))
    return float(b[0].min()), limits, boundary(scores, np.stack(targets))


def learn(root, pairs=PAIRS):
    train = load_normals(root / "train/good")
    group = items.sets.discover(train)
    models = []
    for cell, params in items.discover(train, group):
        bank, frames = items.crops(train, cell, params)
        val, vframes = items.crops(load_normals(root / "validation/good"), cell, params)
        if not (np.isfinite(frames).all() and np.isfinite(vframes).all()):
            continue
        nets = [[film.film_train(bank, s) for s in pair] for pair in pairs]
        models.append((cell, params, group, nets, calibrate(nets, bank, val, group)))
    return models


def decisions(center, raw, signed, calibration):
    floor, (plain, weighted), _ = calibration
    eligible = center >= floor
    hits = signed > weighted
    return (
        (raw > plain).all(),
        hits.all(),
        eligible and hits[0],
        eligible and hits[1],
        eligible and hits.all(),
    )


def proposals(images, models):
    outputs = [{} for _ in images]
    for cell, params, group, nets, calibration in models:
        bank, frames = items.crops(images, cell, params)
        center, raw, signed, scores = evidence(nets, bank, group)
        for i, fr in enumerate(frames.reshape(-1, 2, 3)):
            flags = decisions(center[i], raw[i], signed[i], calibration)
            if not any(flags) or not np.isfinite(fr).all():
                continue
            mask = project(scores[i], fr, images.shape[1:3], calibration[-1])
            out = outputs[i // params[0]]
            for j, ok in enumerate(flags):
                if ok and mask.any():
                    out[j] = out.get(j, False) | mask
    return outputs


def stress(root, models, seed=111):
    """Measure pixel response on new edits before component projection."""
    if not models:
        return []
    val = load_normals(root / "validation/good")
    rng = np.random.default_rng(seed)
    reports = []
    for cell, params, group, nets, calibration in models:
        bank, _ = items.crops(val, cell, params)
        altered, targets = zip(*(film.overlay(im, rng) for im in bank), strict=True)
        center, raw, signed, fields = evidence(nets, np.stack(altered), group)
        flags = np.array(
            [
                decisions(x, y, z, calibration)
                for x, y, z in zip(center, raw, signed, strict=True)
            ]
        )
        target = np.stack(targets) > 0.5
        pred = fields > calibration[-1]
        hits = (target & pred).sum((1, 2))
        dice = 200 * hits / (target.sum((1, 2)) + pred.sum((1, 2))).clip(min=1)
        reports.append(
            {
                "count": len(bank),
                "accepted": flags.sum(0).tolist(),
                "before": float(dice.mean()),
                "after": (dice[:, None] * flags).mean(0).tolist(),
            }
        )
    return reports


def inspector(root):
    models = learn(root)

    def predict(image, previous):
        return proposals(image[None], models)[0].get(4, previous)

    return predict


def collect(root, models):
    if not models:
        return None
    paths = [
        p for group in GROUPS for p in sorted((root / "test" / group).glob("*.png"))
    ]
    rows = {}
    for offset in range(0, len(paths), 32):
        batch = paths[offset : offset + 32]
        images = np.stack([read(p) for p in batch])
        for p, masks in zip(batch, proposals(images, models), strict=True):
            if masks:
                shape = images.shape[1:3]
                group = p.parent.name
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, p, shape)
                )
                rows[group + "/" + p.stem] = [
                    count(masks[j], truth) if j in masks else None for j in range(5)
                ]
    return {
        "limits": [
            [floor, *[v.tolist() for v in limits], bound]
            for *_, (floor, limits, bound) in models
        ],
        "test": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seeds", nargs=4, type=int, default=(*PAIRS[0], *PAIRS[1]))
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != 4:
        parser.error("Use four different seeds")
    pairs = (args.seeds[:2], args.seeds[2:])
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    evaluate = stress if args.stress else collect
    print(
        json.dumps(
            {r.name: evaluate(r, learn(r, pairs)) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
