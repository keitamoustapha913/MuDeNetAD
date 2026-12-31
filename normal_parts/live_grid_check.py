"""Audit the direct scene-to-grid pipeline, skipping other intervening experiments."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from . import grid_contrast_results as contrast
from . import grid_extension_results as extension
from . import grid_fragment_results as fragment
from . import grid_instances_results as instances
from . import grid_material_results as material
from . import grid_path_results as path
from . import grid_residual_results as residual
from . import grid_rim_results as rim
from .live_grid import Grid
from .live_inventory_check import compare, measure, replay
from .live_scene import fit_scenes
from .multi_vacancy_results import annotations


def recheck_mobile(rows, seed):
    from . import mobile_recheck_results, mobile_spectrum_results

    def load(stage):
        with lzma.open(f"normal_parts_mobile_{stage}_results.json.xz") as f:
            return json.load(f)[str(seed)]

    counts = json.loads(Path("normal_parts_mobile_counts_results.json").read_text())[
        str(seed)
    ]
    spectrum, recheck = load("spectrum"), load("recheck")
    result = {}
    for p, items in rows.items():
        updated = mobile_spectrum_results.extend(items, spectrum[p])
        result[p] = mobile_recheck_results.extend(
            updated, recheck[p], spectrum[p], counts[p]
        )
    return result


def apply_grid(rows, seed):
    for stage, module, seeded in (
        ("instances", instances, True),
        ("material", material, True),
        ("fragment", fragment, True),
        ("extension", extension, True),
        ("residual", residual, False),
        ("contrast", contrast, False),
        ("rim", rim, True),
        ("path", path, False),
    ):
        name = f"normal_parts_grid_{stage}_results.json"
        if seeded:
            with lzma.open(name + ".xz") as f:
                records = json.load(f)[str(seed)]
        else:
            records = json.loads(Path(name).read_text())
        rows = {p: module.extend(items, records[p]) for p, items in rows.items()}
    return rows


def check_grid_only(roots, seed):
    from .edge_agreement_results import product_rows

    actual = {}
    for root in roots:
        model = Grid.learn(root, seed)
        if model is not None:
            actual[root.name] = measure(root, model)
    if not actual:
        raise ValueError("No collection qualified for the grid model")
    truth = annotations(roots)
    empty = {p: {k: (n, [[0, 0]]) for k, n in truth[p].items()} for p in actual}
    report = compare(actual, apply_grid(empty, seed), "grid_only")
    records = json.loads(Path("normal_parts_edge_agreement_results.json").read_text())
    final = product_rows(truth, records, seed)
    compare(actual, {p: final[p] for p in actual})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 7))
    parser.add_argument("roots", nargs="+", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--grid-only", action="store_true")
    options.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.grid_only:
        print(json.dumps(check_grid_only(args.roots, args.seed), allow_nan=False))
        raise SystemExit
    scenes = fit_scenes(args.roots, args.seed, recheck=args.recheck, composition=False)
    actual = {}
    for root, scene in zip(args.roots, scenes, strict=True):
        actual[root.name] = measure(root, scene)
    rows = replay(annotations(args.roots), args.seed)[1]
    if args.recheck:
        rows = recheck_mobile(rows, args.seed)
    expected = apply_grid(rows, args.seed)
    print(json.dumps(compare(actual, expected, "grid"), allow_nan=False))
