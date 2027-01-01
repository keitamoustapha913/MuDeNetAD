"""Measure region ranks and compare spatially normalized surprise."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import project
from context_region import regions
from curved_consensus import eligible
from localization_metrics import load_mask
from material_likelihood import Rule, features, field, fit
from material_likelihood_check import bank_for
from normal_parts.data import read
from normal_parts.warning_cache import score


def standardize(samples):
    # Shrink local variance estimates towards the average variance across sites.
    mean = samples.mean(0)
    var = samples.var(0)
    scale = np.sqrt((var + var.mean()) / 2).clip(0.001)
    return lambda x: (x - mean) / scale


def ranked(plane, rule, truth):
    labels, mass = regions(plane, rule.level)
    order = np.argsort(-mass, kind="stable")
    result = []
    for i in order:
        if not i:
            break
        counts = score(project(labels == i, truth.shape), truth)
        result.append([float(mass[i]), counts])
        if counts[1]:
            break
    if not result:
        result = [[0.0, [int(truth.sum()), 0, 0]]]
    return [result[0], len(result) if result[-1][1][1] else None, result[-1]]


def run(root, seed, original):
    if original[:2] != [root.name, seed]:
        raise ValueError("Reference mismatch")
    net = fit(bank_for(root), seed, True)

    def inspect(path):
        return field(net, features(read(path, 320)))

    paths = sorted((root / "train/good").glob("*.png"))
    extra = np.random.default_rng(42).permutation(len(paths))[96:144]
    if len(extra) != 48:
        raise ValueError("Insufficient independent training images")
    transform = standardize(np.stack([inspect(paths[i]) for i in extra]))
    held = np.stack(
        [inspect(p) for p in sorted((root / "validation/good").glob("*.png"))]
    )
    rules = [Rule(held), Rule(transform(held))]
    if [rules[0].level, rules[0].limit] != original[3][1]:
        raise ValueError("Fit changed")
    healthy = []
    details = {}
    for key in eligible(root.name):
        path = root / "test" / (key + ".png")
        plane = inspect(path)
        fields = [plane, transform(plane)]
        if path.parent.name == "good":
            values = [
                float(regions(f, r.level)[1].max())
                for f, r in zip(fields, rules, strict=True)
            ]
            if values[0] != original[4][len(healthy)][1]:
                raise ValueError("Healthy region changed")
            healthy.append(values)
        else:
            truth = load_mask(root, path.parent.name, path, read(path).shape[:2])
            details[key] = [
                ranked(f, r, truth) for f, r in zip(fields, rules, strict=True)
            ]
            if details[key][0][0] != original[5][key][1]:
                raise ValueError("Defect region changed")
    return [root.name, seed, [[r.level, r.limit] for r in rules], healthy, details]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    seed = int(sys.argv[1])
    originals = {
        row[0]: row
        for row in map(
            json.loads, Path(f"material_likelihood_{seed}.txt").read_text().splitlines()
        )
    }
    for path in map(Path, sys.argv[2:]):
        print(
            json.dumps(run(path, seed, originals[path.name]), allow_nan=False),
            flush=True,
        )
