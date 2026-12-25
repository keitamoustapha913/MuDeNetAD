"""Audit sparse changes and regenerate each patch agreement control."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from .consensus_results import expected
from .logical_scan_results import summarize
from .verified_pair_results import validate

SOURCES = ("local", "location", "average", "z1", "z7")
SCALES = ("1", "3", "7")
REFINEMENTS = ("peak", "positive", "fine", "strong")


def audit(record, base):
    scales = {f"{k}_{n}" for k in SOURCES for n in SCALES}
    if record["limits"].keys() != scales or not all(
        np.isfinite(v) for v in record["limits"].values()
    ):
        raise ValueError("Invalid normal calibration")
    changes = record["changes"]
    if changes.keys() != scales | {f"{k}_{n}" for k in SOURCES for n in REFINEMENTS} | {
        "learned"
    }:
        raise ValueError("Incomplete controls")
    for mode, delta in changes.items():
        key = mode.split("_")[0] if mode != "learned" else "average"
        if mode not in scales and not delta.keys() <= changes[key + "_7"].keys():
            raise ValueError("Missing wide response")
        for image, counts in delta.items():
            t, _, p = base[image]
            validate(counts, t)
            if p or not counts[2]:
                raise ValueError("Invalid fallback")
    return {
        "prior": summarize(base),
        **{k: summarize(base | v) for k, v in changes.items()},
    }


def collect(folder, root):
    base, _ = expected(root)
    result = {}
    for name, pairs in base.items():
        result[name] = {}
        for seed, rows in pairs.items():
            with lzma.open(folder / f"{name}_{seed}.xz", "rt") as stream:
                record = json.load(stream)
            reports = record.pop("reports")
            if reports != audit(record, rows):
                raise ValueError(f"Inconsistent reports for {name}/{seed}")
            record["report"] = reports["average_positive"]
            result[name][seed] = record
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.folder, args.root), separators=(",", ":"), allow_nan=False
        )
    )
