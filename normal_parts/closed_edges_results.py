"""Recount contour detections on empty earlier masks across five products."""

import argparse
import json
import math
from pathlib import Path

from . import landmark_offset_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate

METHODS = ("raw", "standard", "both", "enclosing")


def replay(rows, record):
    limits = record["limits"]
    if len(limits) not in (0, 2) or not all(math.isfinite(x) and x > 0 for x in limits):
        raise ValueError("Invalid normal limits")
    if record["images"].keys() != rows.keys():
        raise ValueError("Different image set")
    changes = {k: {} for k in METHODS}
    for key, (t, masks) in record["images"].items():
        validate(rows[key], t)
        if (
            not masks.keys() <= set(METHODS)
            or (masks and not limits)
            or ("both" in masks and not {"raw", "standard"} <= masks.keys())
            or ("enclosing" in masks and "both" not in masks)
        ):
            raise ValueError("Inconsistent decisions")
        for method, (h, p) in masks.items():
            validate([t, h, p], t)
            if method == "enclosing" and p < masks["both"][1]:
                raise ValueError("Selected outline smaller than top proposal")
            if p == 0:
                raise ValueError("Empty proposal")
            if not rows[key][2]:
                changes[method][key] = [t, h, p]
    return {
        k: {"changes": d, "metrics": summarize(rows | d)} for k, d in changes.items()
    }


def run(root, directory=None, *, return_rows=False):
    base = prior.run(root, return_rows=True)
    records = (
        {n: json.loads((directory / f"{n}.json").read_text()) for n in base}
        if directory
        else json.loads((root / "normal_parts_closed_edges_results.json").read_text())
    )
    if records.keys() != base.keys():
        raise ValueError("Incomplete coverage")
    result = {}
    for name, pairs in base.items():
        result[name] = {}
        for seed, rows in pairs.items():
            data = replay(rows, records[name])
            result[name][seed] = data
            rows.update(data["enclosing"]["changes"])
    if return_rows:
        return base
    return records if directory else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
