"""Recount layered predictions with original, corrected and rotated offsets."""

import argparse
import json
import math
from pathlib import Path

from . import contact_confidence_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate

VIEWS = ("original", "refined", "rotated")


def audit(rows, study, reference):
    fits = reference["fits"]
    if (
        rows.keys() != study["images"].keys()
        or rows.keys() != reference["images"].keys()
    ):
        raise ValueError("Different landmark image sets")
    if len(study["errors"]) != 2 or not all(
        math.isfinite(x) and x >= 0 for x in study["errors"]
    ):
        raise ValueError("Invalid validation errors")
    changes = {s: {k: {} for k in (*VIEWS, "fallback", "control")} for s in fits}
    for key, (t, coverage, decisions) in study["images"].items():
        validate(rows[key], t)
        if (
            len(coverage) != 3
            or not all(0 <= d <= 1 and (t or d == 0) for d in coverage)
            or not decisions.keys() <= fits.keys()
        ):
            raise ValueError("Invalid proposal coverage")
        truth, old = reference["images"][key]
        for s in fits:
            masks = decisions.get(s, {})
            if (
                truth != t
                or masks.get("original") != old.get(s, {}).get("fixed")
                or set(masks) - set(VIEWS)
            ):
                raise ValueError("Changed original band decisions")
            for mode, (h, p) in masks.items():
                validate([t, h, p], t)
                if not p or 2 * h / (t + p) > coverage[VIEWS.index(mode)] + 1e-8:
                    raise ValueError("Mask exceeds candidate coverage")
            for mode, source in (("fallback", "refined"), ("control", "rotated")):
                if "original" in masks or source in masks:
                    masks = {**masks, mode: masks.get("original", masks.get(source))}
            for mode, (h, p) in masks.items():
                if p > rows[key][2]:
                    changes[s][mode][key] = [t, h, p]
    return {
        s: {
            mode: {"changes": diff, "metrics": summarize(rows | diff)}
            for mode, diff in modes.items()
        }
        for s, modes in changes.items()
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_band_confidence_results.json").read_text()
    )
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_landmark_offset_results.json").read_text()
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
            images = rows[name][seed]
            checks = audit(images, archive[name][seed], original)
            trials[name][seed] = checks
            images.update(checks[seed]["fallback"]["changes"])
    if return_rows:
        return rows
    products = {
        name: {seed: summarize(images) for seed, images in pairs.items()}
        for name, pairs in rows.items()
    }
    return archive if directory else {"products": products, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
