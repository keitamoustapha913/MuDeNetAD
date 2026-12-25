"""Check the registered surface comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = ("prior", "registered", "recovered", "fallback", "preferred", "consensus")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys() or rows.keys() != run["events"].keys():
        raise ValueError("Different image set")
    boxes = np.asarray(run["boxes"])
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not len(boxes)
        or not np.issubdtype(boxes.dtype, np.integer)
        or (boxes[:, 2:] <= 0).any()
    ):
        raise ValueError("Invalid learned regions")
    for key, masks in rows.items():
        ref = initial[key]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if (
                not all(type(n) is int for n in counts)
                or t != ref[0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts at {key}/{method}")
        raw, surface = masks["registered"], masks["recovered"]
        if (run["events"][key] or raw[2]) and raw != surface:
            raise ValueError(f"Invalid recovery at {key}")
        if masks["fallback"] != (ref if ref[2] else surface):
            raise ValueError(f"Invalid fallback at {key}")
        if masks["preferred"] != (surface if surface[2] else ref):
            raise ValueError(f"Invalid preference at {key}")
        if masks["consensus"] != masks["preferred"]:
            _, hit, size = masks["consensus"]
            if not size or any(
                not 0 <= h - hit <= p - size for _, h, p in (ref, surface)
            ):
                raise ValueError(f"Invalid intersection at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = {
        k: v
        for k, v in load("logical_scan").items()
        if all(r["route"] == "partial" for r in v.values())
    }

    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    reports = {}
    for name, pairs in runs.items():
        if pairs.keys() != prior[name].keys():
            raise ValueError("Different seeds")
        reports[name] = {s: audit(run, prior[name][s]) for s, run in pairs.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    for name, pairs in verify(json.loads(args.archive.read_text()), args.root).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
