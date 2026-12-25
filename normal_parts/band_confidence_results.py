"""Audit band refits against the fixed decision and compare simulated distortions."""

import argparse
import json
import math
from pathlib import Path

from . import contact_confidence_results as prior
from .band_confidence_check import FRESH
from .landmark_band import select
from .logical_scan_results import summarize
from .verified_pair_results import validate

RULES = ("fixed", "equal", "learned")


def check_counts(images, fits):
    for t, proposals in images.values():
        if type(t) is not int or t < 0 or not proposals.keys() <= fits.keys():
            raise ValueError("Invalid trial or annotation")
        for masks in proposals.values():
            if not masks or set(masks) - set(RULES):
                raise ValueError("Unknown decision")
            for h, p in masks.values():
                validate([t, h, p], t)
                if not p:
                    raise ValueError("Empty candidate")


def stress(images, trial, rule):
    dice = []
    alarms = 0
    for t, proposals in images.values():
        h, p = proposals.get(trial, {}).get(rule, (0, 0))
        if t <= 0:
            raise ValueError("Empty simulation")
        alarms += p > 0
        dice.append(2 * h / (t + p))
    return {
        "images": len(dice),
        "alarms": alarms,
        "hits": sum(x > 0 for x in dice),
        "mean": 100 * sum(dice) / len(dice),
    }


def audit(rows, study, original, seed):
    fits, images, synth = (study[k] for k in ("fits", "images", "synthetic"))
    if (
        set(fits) != {seed, *map(str, FRESH)}
        or images.keys() != rows.keys()
        or fits[seed]["models"] != original["models"]
    ):
        raise ValueError("Different refits or images")
    for fit in fits.values():
        if len(fit["weights"]) != 4 or not all(
            map(math.isfinite, [*fit["weights"], fit["limit"], fit["equal_limit"]])
        ):
            raise ValueError("Invalid band calibration")
    check_counts(images, fits)
    for k, (t, proposals) in images.items():
        validate(rows[k], t)
        truth, peaks, masks = original["images"][k]
        if truth != t or proposals.get(seed, {}).get("fixed") != select(peaks, masks):
            raise ValueError("Fixed decision changed")
    if set(synth) != {"straight", "curved", "tinted", "compact"}:
        raise ValueError("Incomplete simulation")
    clean = {k.split("/")[1] for k in rows if k.startswith("good/")}
    for group in synth.values():
        if group.keys() != clean:
            raise ValueError("Different clean images")
        check_counts(group, fits)
    result = {}
    for trial in fits:
        result[trial] = {}
        for rule in RULES:
            diff = {}
            for k, (t, proposals) in images.items():
                h, p = proposals.get(trial, {}).get(rule, (0, 0))
                if p > rows[k][2]:
                    diff[k] = [t, h, p]
            result[trial][rule] = {
                "changes": diff,
                "metrics": summarize(rows | diff),
                "synthetic": {
                    name: stress(group, trial, rule) for name, group in synth.items()
                },
            }
    return result


def run(root, directory=None):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_landmark_band_results.json").read_text()
    )
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_band_confidence_results.json").read_text()
        )
    )
    trials = {}
    for name, pairs in reference.items():
        trials[name] = {}
        for seed, original in pairs.items():
            if directory:
                archive.setdefault(name, {})[seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            trials[name][seed] = audit(
                rows[name][seed], archive[name][seed], original, seed
            )
    return archive if directory else trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
