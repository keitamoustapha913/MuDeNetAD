"""Audit whether a normal part is visible before accepting a broad warning."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .imprint import decision
from .junction_results import run as previous
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("before", "translate", "recheck", "empty", "sensitive", "selected")


def inspect(record, prior):
    limits = record["limits"]
    if not limits or limits.keys() != {str(i) for i in range(len(limits))}:
        raise ValueError("Missing component calibration")
    values = np.asarray(list(limits.values()))
    if (
        values.shape != (len(limits), 3)
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Invalid normal limits")
    if prior.keys() != record["images"].keys():
        raise ValueError("Changed evaluation coverage")
    for k, (truth, ratios, h, p) in record["images"].items():
        validate(prior[k], truth)
        validate([truth, h, p], prior[k][0])
        x = np.asarray(ratios)
        if x.shape != values.shape or not np.isfinite(x).all() or (x[:, 1:] < 0).any():
            raise ValueError("Invalid match statistics")
        if p and x[:, 1].max() <= 1:
            raise ValueError("Uncalibrated local prediction")


def compare(prior, records, components, cuts, surface):
    if records.keys() != {"translate", "rotate"} or any(
        m.keys() != prior.keys() for m in (components, cuts, surface)
    ):
        raise ValueError("Incomplete comparison")
    for record in records.values():
        inspect(record, prior)
    rows = {name: prior.copy() for name in MODES}
    for k, (truth, _, area) in prior.items():
        validate(components[k], truth)
        if cuts[k][0] != truth or surface[k][0] != truth:
            raise ValueError("Different truth area")
        fallback = [truth, *surface[k][1].get("wide", [0, 0])]
        validate(fallback, truth)
        protected = bool(cuts[k][1].keys() & {"paired", "visible", "band"})
        for name in MODES[1:]:
            if (name == "recheck" and not area) or (name == "empty" and area):
                continue
            record = records["translate" if name == "translate" else "rotate"]
            t, ratios, h, p = record["images"][k]
            action = decision(
                ratios,
                area,
                p,
                components[k][2],
                protected,
                1 if name == "sensitive" else 2,
            )
            if action == "surface":
                rows[name][k] = fallback
            elif action == "local":
                rows[name][k] = [t, h, p]
    return rows


def run(root, live=None, *, return_rows=False):
    base = previous(root, root / "normal_parts_junction_live.json.xz", return_rows=True)
    records = read(root / "normal_parts_imprint_results.json.xz")
    components = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    cuts = json.loads((root / "normal_parts_neural_cut_results.json").read_text())
    surface = read(root / "normal_parts_variant_residual_results.json.xz")
    checks = read(live) if live else None
    if records.keys() != base.keys() or (live and checks.keys() != base.keys()):
        raise ValueError("Different seeds")
    result = {}
    for s, products in base.items():
        active = {
            p
            for p, (route, _) in products.items()
            if route == "context" and cuts[s].get(p) and p in surface[s]
        }
        if (
            not active
            or records[s].keys() != active
            or (live and checks[s].keys() != active)
        ):
            raise ValueError("Different active fits")
        pooled = {name: {} for name in MODES}
        result[s] = {}
        for p, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if p in active:
                variants = compare(
                    prior,
                    records[s][p],
                    components[s][p]["images"],
                    cuts[s][p]["images"],
                    surface[s][p]["grouped"]["images"],
                )
                if live:
                    verify_live(checks[s][p], route, variants["selected"])
            if return_rows:
                result[s][p] = route, variants["selected"]
                continue
            result[s][p] = {name: summarize(rows) for name, rows in variants.items()}
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        if return_rows:
            continue
        result[s]["overall"] = {name: summarize(rows) for name, rows in pooled.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
