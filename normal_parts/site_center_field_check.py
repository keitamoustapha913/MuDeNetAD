"""Audit neural center finding and set matching separately from the full detector."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from localization_metrics import load_mask

from . import site_center_field as field
from .data import load_normals, read
from .peak_set import discover
from .site_correspond import fit_shared


def prepare(root):
    paths = sorted(root.glob("train/good/*.png"))
    pop = discover([read(p) for p in paths[::12]])
    print(root.name, pop, flush=True)
    if pop.separation <= 1:
        return None
    train = load_normals(root / "train/good")
    examples = field.examples(train, pop)
    points = examples[2]
    validation = load_normals(root / "validation/good")
    rows = np.stack([field.teacher(im, pop) for im in validation])
    mapping = field.PopulationMap.learn(train.shape[1:3], pop, points, rows)
    return (
        examples,
        field.crops(train, points, pop),
        validation,
        mapping,
        field.cutoff(rows, pop.count),
    )


def evaluate(root, mapping, limit, models):
    pop = mapping.population
    records = {}
    agreement = []
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        group = path.parent.name
        peaks = field.teacher(image, pop)
        neural = field.proposals(models[0].detector, image, pop)
        if group == "good":
            dist = cdist(peaks[: pop.count, 1:], neural[: pop.count, 1:])
            agreement.extend(dist[linear_sum_assignment(dist)] < 2 * pop.radius)
        count, matched = models[0].options(image, neural)
        masks = {
            "gradient": mapping.mask(peaks, limit),
            "count": count,
            "matched": matched,
            "shuffled": models[1].options(image, neural)[1],
            "complete": models[2].options(image, neural)[1],
        }
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for label, mask in masks.items():
            records.setdefault(label, []).append(
                (
                    group == "good",
                    group == "logical_anomalies",
                    mask.sum(),
                    truth.sum(),
                    (mask & truth).sum(),
                )
            )
    print(
        root.name,
        "agreement",
        np.mean(agreement),
        "mixed sensitivity",
        [m.sensitivity for m in models],
    )
    for label, rows in records.items():
        g, l, a, b, t = np.array(rows).T
        healthy, logical = g > 0, l > 0
        print(
            label,
            "healthy alarms",
            sum(a[healthy] > 0),
            "structural alarms",
            sum(a[~(healthy | logical)] > 0),
            "logical hits",
            sum(t[logical] > 0),
            "mean",
            np.mean(200 * t[logical] / (a + b)[logical]),
            "pooled",
            200 * t[logical].sum() / (a + b)[healthy | logical].sum(),
            flush=True,
        )


def run(roots):
    groups = {r: data for r in roots if (data := prepare(r)) is not None}
    if not groups:
        return
    examples, references = zip(*[d[:2] for d in groups.values()], strict=True)
    for seed in (42, 7):
        print("seed", seed, flush=True)
        detector = field.fit(examples, seed)
        encoders = [
            fit_shared(references, seed, shuffle, 400 * len(groups))
            for shuffle in (False, True)
        ]
        for root, (_, reference, validation, mapping, limit) in groups.items():
            models = [
                field.NeuralInventory.learn(
                    mapping,
                    detector,
                    enc,
                    reference,
                    validation,
                    complete_only=complete,
                )
                for enc, complete in (
                    (encoders[0], False),
                    (encoders[1], False),
                    (encoders[0], True),
                )
            ]
            evaluate(root, mapping, limit, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(parser.parse_args().roots)
