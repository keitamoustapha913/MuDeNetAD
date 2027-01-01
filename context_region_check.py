"""Compare area and peak decisions on the same freshly trained score fields."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import fit, maps, project, select
from context_density_check import views
from context_region import RegionRule
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root):
    train = views(sorted((root / "train/good").glob("*.png")))
    valid = views(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = views(paths)
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    prior = next(
        json.loads(line)
        for line in Path("context_density_results.txt").read_text().splitlines()
        if json.loads(line)[0] == root.name
    )
    results = {}
    for seed in (42, 7):
        model = fit(train, seed, False)
        held = np.stack(list(maps(model, valid)))
        peak, level = float(held.max()), float(np.quantile(held, 0.995))
        rules = [RegionRule(held, local) for local in (False, True)]
        baseline = {}
        proposals = [{}, {}]
        for path, field, mask in zip(paths, maps(model, test), truth, strict=True):
            key = path.parent.name + "/" + path.stem
            if int(mask.sum()) != prior[3][key]:
                raise ValueError("Annotation mismatch")
            original = select(field, peak, level)
            if original.any():
                baseline[key] = score(project(original, shape), mask)
            for rows, rule in zip(proposals, rules, strict=True):
                selected = rule.predict(field)
                if selected.any():
                    rows[key] = score(project(selected, shape), mask)
        if [peak, level, baseline] != prior[-1][f"{seed}_0"] or len(paths) != len(
            prior[3]
        ):
            raise ValueError("Original detector did not reproduce")
        results[str(seed)] = [
            [float(rule.limit), rows]
            for rows, rule in zip(proposals, rules, strict=True)
        ]
    return [root.name, results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
