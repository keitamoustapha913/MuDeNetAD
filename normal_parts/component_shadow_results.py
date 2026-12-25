"""Audit typed surface calibration against the preceding five-product predictions."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .stroke_surface_results import baseline, combine
from .verified_pair_results import validate

MODES = tuple(
    f"{training}_{rule}_{mask}"
    for training in ("hard", "uniform")
    for rule in ("types", "pooled", "full")
    for mask in (
        "disk",
        "color",
        "learned",
        "union",
        "single",
        "whole",
        "nearby",
        "padded",
    )
)


def previous(root):
    data = json.loads((root / "normal_parts_stroke_surface_results.json").read_text())
    output = baseline(root)
    for name, pairs in output.items():
        for seed, rows in pairs.items():
            study = data[name][seed]
            changes = combine(rows, study)
            if study["selected"] != {
                "changes": changes,
                "report": summarize(rows | changes),
            }:
                raise ValueError("Surface replay mismatch")
            pairs[seed] = rows | changes
    return output


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete image coverage")
    changes = {k: {} for k in MODES}
    for key, (t, masks) in study["images"].items():
        if rows[key][0] != t:
            raise ValueError("Different annotations")
        for mode, counts in masks.items():
            validate(counts, t)
            if not counts[2] or mode not in MODES:
                raise ValueError("Invalid shadow mask")
            if not rows[key][2]:
                changes[mode][key] = counts
    return {
        k: {"changes": v, "report": summarize(rows | v)} for k, v in changes.items()
    }


def replay(root, directory=None):
    data = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_component_shadow_results.json").read_text()
        )
    )
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    reports = {}
    for name, pairs in previous(root).items():
        reports[name] = {}
        for seed, rows in pairs.items():
            if routes[name][seed]["route"] == "regions":
                if directory:
                    record = json.loads((directory / f"{name}_{seed}.json").read_text())
                    data.setdefault(name, {})[seed] = record
                else:
                    record = data[name][seed]
                checks = audit(rows, record)
                if directory:
                    record["controls"] = checks
                elif checks != record["controls"]:
                    raise ValueError("Archived metric mismatch")
                rows = rows | checks["hard_types_padded"]["changes"]
            elif seed in data.get(name, {}):
                raise ValueError("Unexpected shadow route")
            reports[name][seed] = {"images": len(rows), "metrics": summarize(rows)}
    return data if directory else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
