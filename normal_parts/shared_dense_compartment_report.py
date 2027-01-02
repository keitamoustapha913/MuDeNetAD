"""Measure region assignment and completion against fixed erasure predictions."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_compartment as model
from .shared_dense_archive import write_masks
from .shared_dense_detail import summary
from .shared_dense_erasure import data, move, registered
from .shared_dense_erasure_report import aligned_occupancy, occupancy
from .shared_dense_objects import layout, objects
from .shared_palette_refine_report import load_prior, unpack


def bank(images, masks):
    return np.stack(
        [z for im, m in zip(images, masks, strict=True) for z in model.example(m, im)]
    )


def evaluate(root, seed, base, dataset, archive, save_to=None):
    _, masks, n = base
    imgs, ref, nv, test = dataset
    h = 96 + nv
    _, template, shifts = registered(imgs, ref)
    aligned = np.stack(
        [
            move(m.astype("B"), (-u, -v)) > 0
            for m, (u, v) in zip(masks, shifts, strict=True)
        ]
    )
    old = aligned_occupancy(masks, shifts, n, h)
    prior = np.stack(
        [
            unpack(
                archive[root.name, seed, p.relative_to(root).as_posix()],
                masks.shape[1:],
            )
            for p in test
        ]
    )
    if old is None:
        raise ValueError("No matching occupancy layout")
    if not np.array_equal(old[old.any((1, 2))], prior[old.any((1, 2))]):
        raise ValueError("Occupancy and archive disagree")
    sizes = np.concatenate([objects(m)[1] for m in masks[:h]])
    limit = 1.5 * np.median(sizes)
    minimum = sizes.min()
    nearest = layout(aligned[:h], 96, n)[0] + 1
    score = model.learn(template, aligned[:96], seed)
    regions = model.room(score, n)
    if regions is None:
        yield f"{root.name} {seed} no repeated interiors"
        return
    size, cut, ids = regions
    yield f"{root.name} {seed} interiors {n} area {size} score {cut:.2f} minimum {minimum} surplus {limit:.2f}"
    net = model.trainnet(model.synth(bank(imgs[:96], masks[:96])), seed)
    level, dice = model.threshold(
        net, model.synth(bank(imgs[96:h], masks[96:h]), 1024, 123)
    )
    yield f"{root.name} {seed} validation cut {level:.2f} simulated dice {100 * dice:.3f}"
    outputs = {"prior": prior}
    maps = {"nearest": nearest}
    visited = aligned[:96].any(0)
    center = np.median(template[1][visited])
    simple = model.room(np.exp(-np.abs(template[1].astype("f") - center) / 32), n)
    if simple is not None:
        maps["brightness"] = simple[2]
    maps["interiors"] = ids
    for name, map_ids in maps.items():
        check = np.stack([model.predict(m, map_ids, n, limit) for m in aligned])
        yield f"{root.name} {seed} {name} healthy train alarms {check[:96].any((1, 2)).sum()} validation {check[96:h].any((1, 2)).sum()}"
        # Preserve the earlier erasure review on frames with no occupancy warning.
        erasure = prior & ~old.any((1, 2))[:, None, None]
        outputs[name] = (
            np.stack(
                [
                    move(m.astype("B"), s) > 0
                    for m, s in zip(check[h:], shifts[h:], strict=True)
                ]
            )
            | erasure
        )
    out = outputs["interiors"].copy()
    for i, (m, gray) in enumerate(zip(masks[h:], imgs[h:], strict=True)):
        a = objects(m)[1]
        if len(a) == n and a.min() < minimum and a.max() <= limit:
            out[i] = model.repair(net, m, gray) > level
            yield f"{root.name} {seed} repair {test[i].relative_to(root)} size {a.min()} predicted {out[i].sum()}"
    outputs["complete"] = out
    if save_to is not None:
        with lzma.open(
            save_to / f"shared_dense_compartment_{root.name}_{seed}.txt.xz", "xt"
        ) as stream:
            write_masks(root, seed, out, stream)
    shape = tuple(i * 2 for i in masks.shape[1:])
    labels = [p.parent.name for p in test]
    truth = [
        np.zeros(shape, bool) if l == "good" else load_mask(root, l, p, shape)
        for p, l in zip(test, labels, strict=True)
    ]
    for name, pred in outputs.items():
        yield from summary(root, seed, name, pred, truth, labels)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), base in occupancy(roots).items():
        source = load_prior(f"shared_dense_erasure_{root.name}_{seed}.txt.xz")
        for line in evaluate(root, seed, base, data(root), source, Path(sys.argv[1])):
            print(line, flush=True)
