"""Audit partition discovery, standalone masks and replay against verified counts."""

import argparse
import json
import lzma
from pathlib import Path

from .agreement_calibration_results import audit
from .consensus_results import expected
from .logical_scan_results import summarize
from .partition_context import replace_area
from .verified_pair_results import validate


def baseline(root):
    data, _ = expected(root)

    def load(study):
        return json.loads((root / f"normal_parts_{study}_results.json").read_text())

    patch = load("patch_agreement")
    controls = load("agreement_calibration")
    for product, pairs in data.items():
        for seed, rows in pairs.items():
            previous = controls[product][seed]
            if (
                audit(previous, rows, patch[product][seed])["guard_tail"]
                != previous["report"]
            ):
                raise ValueError("Different patch controls")
            rows.update(previous["changes"]["guard_tail"])
    return data


def replay(base, predictions, unit):
    if base.keys() != predictions.keys():
        raise ValueError("Different image set")
    for key, counts in predictions.items():
        validate(counts, base[key][0])

    def choose(threshold):
        return {
            k: v
            for k, v in predictions.items()
            if replace_area(base[k][2], v[2], threshold)
        }

    full = {k: v for k, v in predictions.items() if v[2]}
    modes = {
        "prior": {},
        "always": full,
        "smaller": choose(0),
        "one": choose(unit / 2),
        "two": choose(unit),
        "three": choose(1.5 * unit),
    }
    return {
        k: {"changes": len(v), "report": summarize(base | v)} for k, v in modes.items()
    }


def compact(record, base):
    if record is None:
        return None
    images = record.pop("images")
    if images.keys() != base.keys():
        raise ValueError("Different coverage")
    for mode, report in record["reports"].items():
        rows = {k: v[mode] for k, v in images.items()}
        for key, counts in rows.items():
            validate(counts, base[key][0])
        if summarize(rows) != report:
            raise ValueError("Different standalone results")
    predictions = {k: v["both_peer"] for k, v in images.items()}
    record["counts"] = {k: v[1:] for k, v in predictions.items() if v[2]}
    unit = record["fit"]["mass_fraction"] * record["area"]
    record["assembly"] = replay(base, predictions, unit)
    return record


def partition_rows(record, base):
    """Reconstruct counts after the selective partition replacement."""
    part = record["partition"]
    rows = base.copy()
    if part is not None:
        unit = part["fit"]["mass_fraction"] * part["area"]
        for key, (hit, area) in part["counts"].items():
            if replace_area(base[key][2], area, unit):
                rows[key] = [base[key][0], hit, area]
    return rows


def verify_live(record, base, live):
    """Check all per-image pixel counts from a fresh fit against the replay."""
    rows = partition_rows(record, base)
    if live != {"active": record["partition"] is not None, "images": rows}:
        raise ValueError("Fresh partition fit differs from archived replay")


def collect(directory, root):
    data = baseline(root)
    results = {}
    for product, pairs in data.items():
        results[product] = {}
        for seed, rows in pairs.items():
            stem = product + "_" + seed
            with lzma.open(directory / f"seam_{stem}.xz", "rt") as stream:
                fitted = compact(json.load(stream), rows)
            studies = {
                mode: json.loads((directory / f"{mode}_{stem}.json").read_text())
                for mode in ("scene", "mass")
            }
            results[product][seed] = {**studies, "partition": fitted}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.directory, args.root), separators=(",", ":"), allow_nan=False
        )
    )
