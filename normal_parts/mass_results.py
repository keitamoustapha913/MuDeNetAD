"""Recount surplus and vacancy unions over all test images of each product."""

import argparse
import json
from pathlib import Path


def summarize(run, condition, method, additions=None):
    if not run["usable"]:
        return None
    record = run[condition]
    footprint = method in ("whole", "once", "repeat")
    calibration = record["mass"]["learned" if footprint else method]
    active = calibration is not None and calibration["limit"] is not None
    label = method if footprint else method + "_union"
    if not active:
        label = "spatial"
    if additions and not additions.keys() <= record["images"].keys():
        raise ValueError("Unknown image in structure check")
    hits = predicted = foreground = clean = structural = overlap = recovered = 0
    scores = []
    for key, item in record["images"].items():
        h, p, _ = item.get(label, (0, 0, []))
        if additions and key in additions:
            if p or not active or item["foreground"] != additions[key][2]:
                raise ValueError(f"Incompatible fallback prediction for {key}")
            h, p = additions[key][:2]
        if footprint and active and "learned_union" in item and method not in item:
            raise ValueError(f"Missing footprint for {key}")
        previous = item.get("spatial", (0, 0, []))
        if key.startswith("structural_anomalies/"):
            structural += int(p > 0)
            continue
        hits += h
        predicted += p
        foreground += item["foreground"]
        if key.startswith("good/"):
            clean += int(p > 0)
        elif item["foreground"]:
            scores.append(2 * h / (p + item["foreground"]))
            overlap += int(h > 0)
            recovered += int(h > 0 and not previous[0])
    return {
        "active": active,
        "logical": len(scores),
        "overlap": overlap,
        "recovered": recovered,
        "clean_alarms": clean,
        "structural_alarms": structural,
        "dice": 2 * hits / (predicted + foreground) if foreground else None,
        "mean": sum(scores) / len(scores) if scores else None,
    }


def compare(runs):
    return {
        name: {
            seed: {
                condition: {
                    m: summarize(run, condition, m)
                    for m in ("nearest", "learned", "whole", "once", "repeat")
                }
                for condition in ("original", "shifted")
            }
            for seed, run in records.items()
        }
        for name, records in runs.items()
    }


def with_structure(runs, structures):
    results = compare(runs)
    for name, records in structures.items():
        for seed, structure in records.items():
            if not structure["usable"]:
                continue
            for condition in ("original", "shifted"):
                for label, rows in structure.get(condition, {}).items():
                    for method in ("learned", "whole", "once", "repeat"):
                        results[name][seed][condition][method + "_" + label] = (
                            summarize(runs[name][seed], condition, method, rows)
                        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--structure", type=Path)
    args = parser.parse_args()
    structures = json.loads(args.structure.read_text()) if args.structure else {}
    print(
        json.dumps(
            with_structure(json.loads(args.archive.read_text()), structures),
            allow_nan=False,
            indent=2,
        )
    )
