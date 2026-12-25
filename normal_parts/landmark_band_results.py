"""Compare layer decisions on the same landmark proposals and earlier masks."""

import argparse
import json
import math
from pathlib import Path

from . import contact_confidence_results as prior
from .film_context import VIEWS
from .landmark_band import select
from .logical_scan_results import summarize
from .verified_pair_results import validate

MODES = (*VIEWS, "vote", "paired", "empty", "layer")


def audit(rows, study):
    models = study["models"]
    if rows.keys() != study["images"].keys() or set(models) != set(VIEWS):
        raise ValueError("Incomplete band study")
    if not all(
        m["positives"] > 0 and math.isfinite(m["limit"]) for m in models.values()
    ):
        raise ValueError("Invalid training report")
    changes = {k: {} for k in MODES}
    for key, (t, peaks, masks) in study["images"].items():
        validate(rows[key], t)
        if peaks and (
            set(peaks) != set(VIEWS) or not all(map(math.isfinite, peaks.values()))
        ):
            raise ValueError("Incomplete peak scores")
        active = {k for k, v in peaks.items() if v > models[k]["limit"]}
        if set(masks) - {"vote"} != active or ("vote" in masks and len(active) != 3):
            raise ValueError("Inconsistent band decisions")
        for h, p in masks.values():
            validate([t, h, p], t)
        options = dict(masks)
        if {"wide", "all"} <= active:
            options["paired"] = masks["all"]
        layer = select(peaks, masks)
        if layer is not None:
            options["layer"] = layer
            if not rows[key][2]:
                options["empty"] = layer
        for mode, counts in options.items():
            if counts[1] > rows[key][2]:
                changes[mode][key] = [t, *counts]
    return {
        k: {"changes": diff, "metrics": summarize(rows | diff)}
        for k, diff in changes.items()
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_crease_context_results.json").read_text()
    )
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_landmark_band_results.json").read_text())
    )
    controls = {}
    for name, pairs in reference.items():
        controls[name] = {}
        for seed in pairs:
            if directory:
                archive.setdefault(name, {})[seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            images = rows[name][seed]
            checks = audit(images, archive[name][seed])
            controls[name][seed] = checks
            images.update(checks["layer"]["changes"])
    if return_rows:
        return rows
    products = {
        name: {seed: summarize(images) for seed, images in pairs.items()}
        for name, pairs in rows.items()
    }
    return archive if directory else {"products": products, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
