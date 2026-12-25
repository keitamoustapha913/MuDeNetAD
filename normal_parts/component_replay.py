"""Refit the same component predictor and check every archived test count."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .axis_refinement import AxisRefinement
from .data import load_normals, read
from .logical_scan_check import count
from .logical_scan_results import summarize
from .role_vacancy_check import GROUPS

# These identify the reference reports only. The model never sees
# the directory name, reference report, or annotated test set.
REFERENCES = (
    ("variant_scan", "recovered"),
    ("region_context", "joined"),
    ("part_contrast", "full"),
    ("axis_refinement", "aligned"),
    ("repeat_surface", "paired"),
)


def references(folder):
    def load(name):
        return json.loads((folder / f"normal_parts_{name}_results.json").read_text())

    original = load("logical_scan")
    result = {}
    for source, key in REFERENCES:
        for name, pairs in load(source).items():
            if (
                name in result
                or name not in original
                or pairs.keys() != original[name].keys()
            ):
                raise ValueError(f"Different products or seeds at {name}")
            result[name] = {}
            for seed, run in pairs.items():
                reference = original[name][seed]["images"]
                if run["images"].keys() != reference.keys():
                    raise ValueError(f"Different test images at {name}/{seed}")
                rows = {k: masks[key] for k, masks in run["images"].items()}
                for image, (truth, hits, prediction) in rows.items():
                    if truth != reference[image][0] or not 0 <= hits <= min(
                        truth, prediction
                    ):
                        raise ValueError(f"Invalid counts at {name}/{seed}/{image}")
                result[name][seed] = rows
    if result.keys() != original.keys():
        raise ValueError("Incomplete product coverage")
    return result


def evaluate(root, seed, *, predictor=AxisRefinement):
    model = predictor.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    results = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            prediction = model.predict(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            results[group + "/" + path.stem] = count(prediction, truth)
    return results


def compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("Different image set")
    for image, counts in actual.items():
        if counts != expected[image]:
            raise ValueError(
                f"Different prediction counts at {image}: {counts} versus {expected[image]}"
            )
    return summarize(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--reports", type=Path, default=Path("."))
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    actual = evaluate(args.root, args.seed)
    expected = references(args.reports)[args.root.name][str(args.seed)]
    print(json.dumps(compare(actual, expected), allow_nan=False))
