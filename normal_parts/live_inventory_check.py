"""Measure fresh inventory masks and compare them with the material-stage replay."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .live_inventory import learn
from .live_scene import Scene
from .logical_scan_check import count
from .material_regions_results import region_rows, summarize_rows
from .mixture_shortage_results import replace
from .multi_vacancy_results import annotations
from .role_vacancy_check import GROUPS
from .scene_extent_results import extend


def measure(root, model):
    samples = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image)
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            samples[group + "/" + path.stem] = count(mask, truth)
    return samples


def compare(actual, expected, stage="inventory"):
    result = {}
    if actual.keys() != expected.keys():
        raise ValueError("Unexpected collections")
    for product, records in actual.items():
        prior = expected[product]
        if records.keys() != prior.keys():
            raise ValueError(f"{product}: incomplete photograph set")
        result[product] = {}
        for key, counts in records.items():
            n, masks = prior[key]
            if counts != [n, *masks[-1]]:
                raise ValueError(
                    f"{product}/{key}: measured {counts}, expected {[n, *masks[-1]]}"
                )
            result[product][key] = n, [[0, 0], counts[1:]]
    return summarize_rows(result.items(), (stage,))


def replay(truth, seed):
    def archive(stage):
        path = Path(f"normal_parts_{stage}_results.json")
        return json.loads(path.read_text())[str(seed)]

    materials = dict(region_rows(truth, seed, archive("material_regions")))
    mixtures, scenes = archive("mixture_shortage"), archive("scene_extent")
    whole = {
        p: extend(replace(rows, mixtures[p], 2), scenes[p])
        for p, rows in materials.items()
    }
    return materials, whole


def check(roots, models, seed):
    actual, final = {}, {}
    for root, model in zip(roots, models, strict=True):
        actual[root.name] = measure(root, model)
        final[root.name] = measure(root, Scene.fit(root, model, seed))
    materials, whole = replay(annotations(roots), seed)
    return compare(actual, materials), compare(final, whole, "scene")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 7))
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    models = learn(args.roots, args.seed)
    print(json.dumps(check(args.roots, models, args.seed), allow_nan=False))
