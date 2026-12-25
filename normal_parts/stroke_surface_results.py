"""Recount surface fallbacks and compare training and calibration controls."""

import argparse
import json
import lzma
from pathlib import Path

from .logical_scan_results import summarize
from .span_step_results import replay_rows as baseline
from .stroke_surface import WIDTHS
from .verified_pair_results import validate

MODES = tuple(
    f"{k}_{w}" for k in ("held", "all", "tail", "trim0", "trim1") for w in WIDTHS
)


def compact(rows, record):
    if rows.keys() != record["images"].keys():
        raise ValueError("Incomplete surface measurements")
    changes = {k: {} for k in MODES}
    for key, (truth, predictions) in record["images"].items():
        if rows[key][0] != truth:
            raise ValueError("Different annotations")
        for mode, counts in predictions.items():
            validate(counts, truth)
            if not counts[2] or mode not in MODES:
                raise ValueError("Invalid surface proposal")
            if not rows[key][2]:
                changes[mode][key] = counts
    return {"limits": record["limits"], "changes": changes}


def collect(root, directory):
    data = {}
    for name, pairs in baseline(root).items():
        data[name] = {}
        for seed, rows in pairs.items():
            controls = {}
            for kind in ("stroke", "basic"):
                with lzma.open(directory / f"{kind}_{name}_{seed}.xz") as f:
                    controls[kind] = compact(rows, json.load(f))
            data[name][seed] = controls
    return data


def combine(rows, controls, rule="selected"):
    from .stroke_surface import choose

    choices = {}
    for kind in ("stroke", "basic"):
        masks = {}
        for mode, changes in controls[kind]["changes"].items():
            for key, counts in changes.items():
                validate(counts, rows[key][0])
                if rows[key][2] or not counts[2]:
                    raise ValueError("Invalid fallback")
                masks.setdefault(key, {})[mode] = counts
        for key, proposals in masks.items():
            if rule == "unconfirmed":
                result = proposals.get("all_7")
            elif rule in ("stroke", "basic") and kind != rule:
                continue
            else:
                selection = (
                    rule
                    if rule in ("all", "trim0", "trim1")
                    else ("adaptive" if kind == "stroke" else "trim1")
                )
                result = choose(proposals, selection)
            if result is not None:
                choices.setdefault(key, result)
    return choices


def replay(root, directory=None):
    data = (
        collect(root, directory)
        if directory
        else json.loads((root / "normal_parts_stroke_surface_results.json").read_text())
    )
    reports = {}
    for name, pairs in baseline(root).items():
        reports[name] = {}
        for seed, rows in pairs.items():
            record = data[name][seed]
            changes = combine(rows, record)
            metrics = summarize(rows | changes)
            if directory:
                record["selected"] = {"changes": changes, "report": metrics}
            elif record["selected"] != {"changes": changes, "report": metrics}:
                raise ValueError("Different archived metrics")
            reports[name][seed] = {"images": len(rows), "metrics": metrics}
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
