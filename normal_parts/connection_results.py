"""Audit paired connection decisions against the last integrated path inspector."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .connection_inspector import decision
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def compare(prior, stage, outline):
    inspect(prior, outline)
    if (
        prior.keys() != stage["images"].keys()
        or prior.keys() != outline["depth"].keys()
    ):
        raise ValueError("Incomplete connection records")
    limits = stage["limits"]
    q = np.asarray(limits["quantiles"])
    if (
        q.shape != (5, 3)
        or not np.isfinite(q).all()
        or (np.diff(q, axis=0) < 0).any()
        or not 0 < limits["area"] < np.inf
    ):
        raise ValueError("Invalid normal calibration")
    bounds = np.asarray([outline["limits"][g] for g in ("train", "val")])
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or (bounds < 0).any():
        raise ValueError("Invalid extent calibration")
    options = {
        "selected": {},
        "no_clear": {"clear": False},
        "no_trim": {"trim": False},
        "no_expand": {"expand": False},
        "quarter": {"fraction": 0.25},
        "half": {"fraction": 0.5},
        "q75": {"quantile": 1},
        "q95": {"quantile": 3},
        "appearance_only": {},
    }
    variants = {name: prior.copy() for name in options}
    for key, score in stage["images"].items():
        if score is None:
            continue
        shape = outline["depth"][key]
        if (
            len(score) != 4
            or not np.isfinite(score).all()
            or score[3] not in (0, 1)
            or shape is None
            or len(shape) != 3
            or not np.isfinite(shape).all()
            or shape[2] not in (0, 1)
        ):
            raise ValueError("Invalid connection observation")
        truth, _, area = prior[key]
        for name, kwargs in options.items():
            value = [-np.inf, *score[1:]] if name == "appearance_only" else score
            mode = decision(area, value, shape, limits, bounds.max(0), **kwargs)
            if mode is not None:
                pair = [0, 0] if mode == "clear" else outline["images"][key][1][mode]
                variants[name][key] = [truth, *pair]
    return {"before": prior, **variants}


def run(root, fits=None, *, return_rows=False):
    base = read(root / "normal_parts_junction_live.json.xz")
    records = read(root / "normal_parts_connection_witness_results.json.xz")
    outline = read(root / "normal_parts_connection_extent_results.json.xz")
    checks = read(fits) if fits is not None else None
    if (
        set(base) != {"42", "7"}
        or set(records) != {"42", "7", "13", "99"}
        or (checks is not None and checks.keys() != base.keys())
    ):
        raise ValueError("Missing connection fits")
    reports = {}
    for seed, products in base.items():
        prior = products["splicing_connectors"]
        rows = prior["images"]
        variants = compare(rows, records[seed], outline)
        if checks is not None:
            verify_live(checks[seed], prior["route"], variants["selected"])
        if return_rows:
            reports[seed] = variants["selected"]
            continue
        for extra in ("13", "99"):
            variants[extra] = compare(rows, records[extra], outline)["selected"]
        reports[seed] = {name: summarize(data) for name, data in variants.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
