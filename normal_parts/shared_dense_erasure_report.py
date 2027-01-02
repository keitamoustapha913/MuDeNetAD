"""Measure the same erasure network on all five test collections."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .shared_dense_detail import segment, summary
from .shared_dense_erasure import (
    calibrated,
    data,
    fitcut,
    move,
    patches,
    predict,
    registered,
)
from .shared_dense_objects import layout, outlines


def collect(roots):
    return [data(r) for r in roots]


def aligned_occupancy(masks, shifts, count, held):
    aligned = np.stack(
        [
            move(m.astype("B"), (-u, -v)) > 0
            for m, (u, v) in zip(masks, shifts, strict=True)
        ]
    )
    result = layout(aligned, 96, count)
    if result is None:
        return None
    ids, ratios = result
    out = outlines(aligned, ids, ratios, held)
    return np.stack(
        [
            move(m.astype("B"), s) > 0
            for m, s in zip(out[held:], shifts[held:], strict=True)
        ]
    )


def compare_blank(prior, out):
    return np.where(prior.any((1, 2))[:, None, None], prior, out)


def difference(images, template, shifts, nv):
    # Compare the same calibration with a simple local brightness deficit.
    raw = np.stack(
        [
            move(
                (template[0].astype("f") - cv.dilate(im, np.ones((3, 3), "B"))) / 128,
                s,
            )
            for im, s in zip(images, shifts, strict=True)
        ]
    )
    _, control = calibrated(raw, 96 + nv)
    return control


def evaluate(roots, sets, eligible):
    rng = np.random.default_rng(42)
    rows = [patches(x[:96], ref, rng) for x, ref, _, _ in sets]
    for seed in [42, 7]:
        net = fitcut(np.concatenate(rows), seed)
        for i, (r, (imgs, ref, nv, test)) in enumerate(zip(roots, sets, strict=True)):
            images, template, shifts = registered(imgs, ref)
            shape = tuple(v * 2 for v in imgs.shape[1:])
            labels = [p.parent.name for p in test]
            truth = [
                np.zeros(shape, bool) if l == "good" else load_mask(r, l, p, shape)
                for p, l in zip(test, labels, strict=True)
            ]
            models = {"shared": net}
            old = None
            if (r, seed) in eligible:
                old, masks, count = eligible[r, seed]
                aligned = aligned_occupancy(masks, shifts, count, 96 + nv)
                if aligned is None:
                    aligned = old
            if old is not None:
                yield from summary(r, seed, "prior", old, truth, labels)
                yield from summary(r, seed, "aligned", aligned, truth, labels)
                control = difference(images, template, shifts, nv)
                yield from summary(
                    r,
                    seed,
                    "difference",
                    compare_blank(aligned, control),
                    truth,
                    labels,
                )
                models["excluded"] = fitcut(
                    np.concatenate(rows[:i] + rows[i + 1 :]), seed
                )
            for name, model in models.items():
                fields = np.stack(
                    [
                        move(f, s)
                        for f, s in zip(
                            predict(model, images, template), shifts, strict=True
                        )
                    ]
                )
                limits, out = calibrated(fields, 96 + nv)
                yield f"{r.name} {seed} {name} limits {limits[0]:.4f} {limits[1]:.5f}"
                yield from summary(r, seed, name, out, truth, labels)
                if old is not None:
                    combined = compare_blank(old, out)
                    yield from summary(
                        r,
                        seed,
                        name + "_aligned",
                        compare_blank(aligned, out),
                        truth,
                        labels,
                    )
                    yield from summary(
                        r, seed, name + "_review", combined, truth, labels
                    )
                    for p, before, after in zip(test, old, combined, strict=True):
                        if not np.array_equal(before, after):
                            yield f"{r.name} {seed} {name} changed {p.relative_to(r)} {after.sum()}"


def occupancy(roots):
    from .data import read
    from .shared_dense_objects import detect
    from .shared_dense_refine import Contrast, Occupancy
    from .shared_dense_route import fit_shared
    from .shared_dense_slots import grid, load_collections

    cols = load_collections(roots)
    models = {seed: fit_shared(cols, seed) for seed in (42, 7)}
    eligible = {}
    for root, train in zip(roots, cols, strict=True):
        valid = sorted(root.glob("validation/good/*.png"))
        healthy = [grid(read(p)) for p in valid]
        for seed, net in models.items():
            proposal, _, similar = detect(train, healthy, len(valid), net)
            if not similar:
                continue
            paths = sorted(root.glob("train/good/*.png"))[: len(train)] + valid
            test = sorted(root.glob("test/*/*.png"))
            x = np.stack(
                [
                    cv.resize(
                        read(p), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA
                    )
                    for p in paths + test
                ]
            )
            detector = Occupancy.learn(
                Contrast(net), x[: len(paths)], len(train), proposal.count
            )
            if detector is not None:
                eligible[root, seed] = (
                    detector.predict(x[len(paths) :]),
                    segment(detector.net, detector.proposal, x),
                    proposal.count,
                )
    return eligible


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if len(roots) < 2 or len({r.resolve() for r in roots}) != len(roots):
        raise ValueError("Supply distinct product collections")
    for line in evaluate(roots, collect(roots), occupancy(roots)):
        print(line, flush=True)
