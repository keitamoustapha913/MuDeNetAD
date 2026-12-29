"""Measure how much signed pattern totals tell us about the location of a defect."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_pattern_mass as mass
from .data import read
from .site_swap_calibration import areas, predictions


def grid(ids, weights):
    return np.stack(
        [
            cv.resize(weights[row].astype("f"), (16, 16), interpolation=cv.INTER_AREA)
            for row in ids
        ]
    )


def contributions(bank, images):
    """Allocate squared standardized count error to individual grid cells."""
    spread = bank.sum((1, 2)).std(0).clip(1e-6)
    delta = (images - bank.mean(0)) / spread
    total = delta.sum((1, 2))
    return (delta * total[:, None, None]).sum(-1).reshape(len(images), -1)


def predict(group, seed):
    words = mass.vocabulary(group[0], seed)
    bank = mass.encode(words, group[0])
    weights = mass.learn(words, mass.blocks(bank, len(words)), seed, signed=True)
    reference = grid(bank, weights)
    val, test = [
        contributions(reference, grid(mass.encode(words, x), weights))
        for x in group[1:]
    ]
    return predictions(val, test, 1)[-1]


def controls(mask, area, hit):
    """Same alarms, original locations, half-turn and all nonidentity cyclic shifts."""
    if not np.all(area == area[0]):
        raise ValueError("Mask exchange requires equal pixel areas within a collection")
    active = mask.any(1)
    count = int(active.sum())
    overlap = (mask * hit).sum()
    turned = (mask[:, ::-1] * hit).sum()
    exchanged = overlap
    if count > 1:
        all_pairs = mask[active].sum(0) @ hit[active].sum(0)
        exchanged = (all_pairs - overlap) / (count - 1)
    return np.array(
        [
            (mask * area).sum() + hit.sum(),
            overlap,
            turned,
            exchanged,
            (mask[:, ::-1] * area).sum() + hit.sum(),
            count,
        ]
    )


def truth(root):
    result = []
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            shape = read(path).shape[:2]
            mask = (
                np.zeros(shape, bool)
                if group == "good"
                else load_mask(root, group, path, shape)
            )
            result.append(areas(mask))
    return np.stack(result).transpose(1, 0, 2)


def show(seed, name, row):
    print(
        seed,
        name,
        int(row[-1]),
        (200 * row[1:4] / row[[0, 4, 0]]).round(4).tolist(),
        flush=True,
    )


def check(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    totals = {s: np.zeros(6) for s in (42, 7)}
    for root in roots:
        group = mass.photos(root)
        area, hit = truth(root)
        for seed in totals:
            row = controls(predict(group, seed), area, hit)
            totals[seed] += row
            show(seed, root.name, row)
    for seed, row in totals.items():
        show(seed, "all", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(parser.parse_args().roots)
