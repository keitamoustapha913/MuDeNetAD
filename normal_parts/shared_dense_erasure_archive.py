"""Audit the edge recovery network after turning the inspection images."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .shared_dense_archive import write_masks
from .shared_dense_erasure import calibrated, fitcut, move, patches, predict, registered
from .shared_dense_erasure_report import (
    aligned_occupancy,
    collect,
    compare_blank,
    difference,
    occupancy,
)


def inspect(model, images, ref, nv, turn):
    x = np.rot90(images, turn, axes=(1, 2))
    t = np.rot90(ref, turn, axes=(1, 2))
    aligned, template, shifts = registered(x, t)
    fields = np.stack(
        [
            move(f, s)
            for f, s in zip(predict(model, aligned, template), shifts, strict=True)
        ]
    )
    _, out = calibrated(fields, 96 + nv)
    return np.rot90(out, -turn, axes=(1, 2))


def audit(r, seed, model, dataset, base, save_to):
    images, ref, nv, test = dataset
    old, masks, count = base
    aligned, template, shifts = registered(images, ref)
    control = difference(aligned, template, shifts, nv)
    prior = aligned_occupancy(masks, shifts, count, 96 + nv)
    if prior is None:
        prior = old
    shape = tuple(i * 2 for i in prior.shape[1:])
    truth = [
        np.zeros(shape, bool)
        if p.parent.name == "good"
        else load_mask(r, p.parent.name, p, shape)
        for p in test
    ]
    for turn in (0, 1):
        extra = inspect(model, images, ref, nv, turn)
        out = compare_blank(prior, extra)
        if turn == 0:
            pairs = []
            for p, before, simple, neural, y in zip(
                test, prior, control, out, truth, strict=True
            ):
                if p.parent.name != "logical_anomalies" or before.any():
                    continue
                pair = []
                for mask in (simple, neural):
                    full = mask.repeat(2, axis=0).repeat(2, axis=1)
                    pair.append(200 * (full & y).sum() / (full.sum() + y.sum()))
                pairs.append(pair)
                yield f"{r.name} {seed} blank {p.name} difference {pair[0]:.3f} neural {pair[1]:.3f}"
            if pairs:
                a, b = np.mean(pairs, axis=0)
                yield f"{r.name} {seed} blank mean difference {a:.3f} neural {b:.3f}"
        if turn == 0 and save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_erasure_{r.name}_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(r, seed, out, stream)
        for group in ("logical_anomalies", "structural_anomalies"):
            added = matches = alarms = 0
            area = total = overlap = 0
            for p, before, after, y in zip(test, prior, out, truth, strict=True):
                if p.parent.name not in (group, "good"):
                    continue
                pred = (
                    cv.resize(
                        after.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                )
                area += int(pred.sum())
                total += int(y.sum())
                hit = int((pred & y).sum())
                overlap += hit
                matches += int(hit > 0)
                added += int(hit > 0 and not before.any())
                alarms += int(not y.any() and pred.any())
            yield f"{r.name} {seed} turns {turn} {group} hits {matches} recovered {added} alarms {alarms} area {area} actual {total} overlap {overlap} dice {200 * overlap / (area + total):.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    sets = collect(roots)
    rng = np.random.default_rng(42)
    rows = np.concatenate([patches(x[:96], ref, rng) for x, ref, _, _ in sets])
    for (r, seed), base in occupancy(roots).items():
        for line in audit(
            r, seed, fitcut(rows, seed), sets[roots.index(r)], base, Path(sys.argv[1])
        ):
            print(line, flush=True)
