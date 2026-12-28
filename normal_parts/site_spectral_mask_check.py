"""Measure standalone masks, ranking limits and cell resolution separately."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_spectral_context, site_spectral_mask
from .data import read
from .grid_context import describe
from .site_agreement_check import normal


def areas(shape, side):
    ids = cv.resize(
        np.arange(side * side, dtype="f").reshape(side, side),
        shape[::-1],
        interpolation=cv.INTER_NEAREST,
    ).astype(int)
    return ids, np.bincount(ids.ravel(), minlength=side * side)


def counts(truth, side):
    ids, area = areas(truth.shape, side)
    hits = np.bincount(ids[truth.astype(bool)], minlength=side * side)
    return np.stack((hits, area))


def best(scores, cells):
    """Diagnostic per-image maximum over thresholds. Equal scores stay together."""
    hit, area = cells[:, 0], cells[:, 1]
    s = scores.reshape(hit.shape)
    idx = np.argsort(-s, axis=1)

    def ordered(x):
        return np.take_along_axis(x, idx, axis=1)

    z = ordered(s)
    end = np.column_stack([z[:, 1:] != z[:, :-1], np.ones(len(z), bool)])
    dice = (
        200
        * ordered(hit).cumsum(1)
        / (hit.sum(1, keepdims=True) + ordered(area).cumsum(1))
    )
    return np.where(end, dice, 0).max(1)


def evaluate(scores, cells, good_areas, alarm, outline):
    n = len(cells)
    hits, areas = cells[:, 0], cells[:, 1]
    predicted = site_spectral_mask.masks(scores, alarm, outline).reshape(
        len(scores), -1
    )
    chosen = predicted[:n]
    actual = hits.sum(1)
    correct = (chosen * hits).sum(1)
    marked = (chosen * areas).sum(1)
    extra = (predicted[n:] * good_areas).sum()
    return np.array(
        [
            200 * correct.sum() / (actual.sum() + marked.sum() + extra),
            np.mean(200 * correct / (actual + marked)),
            best(scores[:n], cells).mean(),
            (~chosen.any(1)).sum(),
            (correct > 0).sum(),
            predicted[n:].any(1).sum(),
        ]
    )


def options(train, seed):
    yield "raw", lambda x: x
    for side in (3, 5):
        yield (
            f"mean{side}",
            lambda scores, size=side: np.stack(
                [cv.blur(x, (size, size)) for x in scores]
            ),
        )
    for spatial in (False, True):
        net = site_spectral_mask.fit(train, seed, spatial=spatial)
        yield (
            "spatial" if spatial else "point",
            lambda scores, model=net: site_spectral_mask.decode(model, scores),
        )


def target(root, side, model=None, validation=None):
    def grids(split, kind="good"):
        for path in sorted((root / split / kind).glob("*.png")):
            im = read(path)
            yield describe(im, side), im.shape[:2], path

    if model is None:
        model = site_spectral_context.Context.learn(
            np.stack([g for g, _, _ in grids("train")])
        )
    if validation is None:
        validation = np.stack([g for g, _, _ in grids("validation")])
    test, cells = zip(
        *[
            (g, counts(load_mask(root, "logical_anomalies", path, shape), side))
            for g, shape, path in grids("test", "logical_anomalies")
        ],
        strict=True,
    )
    good, good_areas = zip(
        *[(g, areas(shape, side)[1]) for g, shape, _ in grids("test")], strict=True
    )
    return (
        model,
        np.concatenate([validation, np.stack(test), np.stack(good)]),
        len(validation),
        np.stack(cells),
        np.stack(good_areas),
    )


def run(roots, side=16, joint_only=False):
    if joint_only and side != 16:
        raise ValueError("Joint fit uses the 16-cell grid")
    if len({r.resolve() for r in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    val = {r: normal(r, "validation") for r in roots}
    train = {r: normal(r, "train") for r in roots}
    shared = {
        s: site_spectral_mask.SharedMask.learn(list(train.values()), s)
        for s in (42, 7)
        if side == 16
    }
    models = {r: site_spectral_context.Context.learn(train[r]) for r in roots}
    samples = {r: m.examples(val[r]) for r, m in models.items()}
    training = {r: m.score(val[r], m.analytic(0.25)) for r, m in models.items()}
    for root in roots:
        cached = (models[root], val[root]) if side == 16 else ()
        model, data, k, cells, good_areas = target(root, side, *cached)
        print(
            root.name, "grid", best(cells[:, 0] / cells[:, 1], cells).mean(), flush=True
        )
        for seed in (42, 7):
            if side == 16:
                detector = shared[seed].adapt(train[root], val[root])
                maps = detector.fields(data[k:])
                print(
                    root.name,
                    seed,
                    "joint adapted",
                    evaluate(
                        maps, cells, good_areas, detector.alarm, detector.outline
                    ).round(3),
                    flush=True,
                )
            if joint_only:
                continue
            net = site_spectral_context.fit(
                [v for r, v in samples.items() if r != root], seed
            )
            scores = model.score(data, model.gains(net))
            for label, transform in options(
                [v for r, v in training.items() if r != root], seed
            ):
                alarm, outline = site_spectral_mask.limits(scores[:k], transform)
                fields = transform(scores[k:])
                for kind, cut in (("fixed", alarm), ("adapted", outline)):
                    row = evaluate(fields, cells, good_areas, alarm, cut)
                    print(root.name, seed, label, kind, row.round(3), flush=True)
        del data, model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--side", type=int, choices=(16, 32), default=16)
    parser.add_argument("--joint-only", action="store_true")
    args = parser.parse_args()
    run(args.roots, args.side, args.joint_only)
