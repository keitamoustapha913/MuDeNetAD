"""Replay signed and unsigned displacement checks against the last five-product run."""

import argparse
import json
from pathlib import Path

from .attachment_rank_results import replay_rows as attachment_rows
from .logical_scan_results import summarize
from .verified_pair_results import validate

MODES = ("signed", "signed_held", "absolute", "absolute_held")


def audit(rows, record):
    if rows.keys() != record["images"].keys():
        raise ValueError("Incomplete image coverage")
    changes = {k: {} for k in MODES}
    for key, (truth, masks) in record["images"].items():
        if truth != rows[key][0]:
            raise ValueError("Different annotations")
        for mode, counts in masks.items():
            validate(counts, truth)
            if not counts[2] or mode not in MODES:
                raise ValueError("Invalid proposal")
            if not rows[key][2]:
                changes[mode][key] = counts
    return {
        k: {"changes": v, "report": summarize(rows | v)} for k, v in changes.items()
    }


def replay_rows(root, directory=None):
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    baseline = attachment_rows(root)
    output = (
        {}
        if directory
        else json.loads((root / "normal_parts_span_step_results.json").read_text())
    )
    for name, pairs in baseline.items():
        for seed, rows in pairs.items():
            if routes[name][seed]["route"] != "linked":
                if seed in output.get(name, {}):
                    raise ValueError("Unexpected route")
                continue
            if directory:
                record = json.loads((directory / f"{name}_{seed}.json").read_text())
                output.setdefault(name, {})[seed] = record
            else:
                record = output[name][seed]
            controls = audit(rows, record)
            if directory:
                record["controls"] = controls
            elif controls != record["controls"]:
                raise ValueError("Inconsistent archive")
            pairs[seed] = rows | controls["signed"]["changes"]
    return output if directory else baseline


def replay(root, directory=None):
    data = replay_rows(root, directory)
    if directory:
        return data
    return {
        name: {
            seed: {"images": len(rows), "metrics": summarize(rows)}
            for seed, rows in pairs.items()
        }
        for name, pairs in data.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
