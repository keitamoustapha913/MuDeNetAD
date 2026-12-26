"""Audit ridge transfer onto earlier predictions, including the radial correction."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .abundance_progress import verified_rows
from .fragment_progress import summarize_products
from .radial_progress import comparison as baseline
from .radial_progress import progress as previous
from .repair_audit import change
from .substance_results import combine, read, summarize
from .verified_pair_results import validate
from .warning_cache import verified_masks


def replay(old, guard, seed, start, data, widths, policy, index):
    result = old.copy()
    record = data[start]
    if not isfinite(record["limit"]) or record["limit"] < 0:
        raise ValueError("Invalid line limit")
    for k, item in record["images"].items():
        if not isfinite(item["value"]) or item["value"] <= record["limit"]:
            raise ValueError("Invalid ridge response")
        row = old[k]
        joined = combine(row, item["mask"], item[seed])
        if not item[seed][2]:
            continue
        gap, *options = widths[k][start]
        if len(options) != 5 or type(gap) is not int or not 0 <= gap <= 16:
            raise ValueError("Invalid width trial")
        for counts in options:
            validate(counts, row[0])
            if (
                counts != row
                and not 0 <= counts[1] - joined[1] <= counts[2] - joined[2]
            ):
                raise ValueError("Expected expanded ridge")
        if guard[k][2]:
            continue
        selected = options[index]
        if policy == "ridge":
            selected = joined
        elif (
            policy == "gap"
            and not gap
            or policy == "majority"
            and selected[2] - row[2] > 2 * (joined[2] - row[2])
        ):
            continue
        result[k] = selected
    return result


def comparison(root):
    data = read(root / "normal_parts_lines_variable.json.xz")
    widths = read(root / "normal_parts_line_gaps.json.xz")
    inventory = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    whole = read(root / "normal_parts_lines_whole.json.xz")
    from .edge_progress import comparison as incoming

    source = incoming(root)[0]
    base = baseline(root)[0]
    if set(data) != {"42", "7", "13", "31"} or widths.keys() != base.keys():
        raise ValueError("Incomplete fits")
    selected = {}
    results = {}
    for s, old in base.items():
        guard = inventory[s]["screw_bag"]["images"]
        results[s] = {}
        if whole.keys() != data.keys():
            raise ValueError("Incomplete frame control")
        results[s]["frame_alarms"] = {
            start: [
                sum(k.startswith("good/") for k in group[start]["images"])
                for group in (whole, data)
            ]
            for start in data
        }
        for start in data:
            if any(source[s][k] != old[k] for k in data[start]["images"]):
                raise ValueError("Ridge comparison uses stale prior counts")
            options = {}
            for policy in ("ridge", "all", "gap", "majority"):
                for index in range(5):
                    rows = replay(old, guard, s, start, data, widths[s], policy, index)
                    options[f"{policy}_{index}"] = summarize(rows)
                    if policy == "majority" and index == 1 and s == start:
                        selected[s] = rows
                        results[s]["effect"] = change(old, rows)
            results[s][start] = options
    return selected, results


def progress(root, dataset=None, cache=None):
    previous(root)
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    chosen, results = comparison(root)
    for s, rows in chosen.items():
        if dataset is not None:
            for _ in verified_masks(dataset, cache, s, {"images": rows}):
                pass
        products[s]["breakfast_box"] = material[s]["images"]
        products[s]["screw_bag"] = rows
    return summarize_products(products) | {
        "lines": results,
        "verified": dataset is not None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("ROOT", "CACHE"))
    print(
        json.dumps(
            progress(Path("."), *(parser.parse_args().verify or [])), allow_nan=False
        )
    )
