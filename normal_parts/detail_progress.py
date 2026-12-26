"""Recount adjacent matches and control for ordinary repeated detail."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .fragment_progress import summarize_products
from .line_progress import comparison as baseline
from .line_progress import progress as previous
from .paired_detail import accepted
from .repair_audit import change
from .substance_results import read, summarize
from .verified_pair_results import validate
from .warning_cache import verified_masks


def replay(old, guard, records):
    if set(records) != {k for k, v in old.items() if v[2] and not guard[k][2]}:
        raise ValueError("Unpaired compact warnings")
    modes = {name: old.copy() for name in ("all", "normal", "self", "0", "1", "2")}
    for k, data in records.items():
        if not data:
            continue
        p, free, refs, row = (data[key] for key in ("match", "free", "refs", "union"))
        if (
            len(refs) != 72
            or not 0 < p <= free + 1e-5
            or not all(0 <= v <= 1.00001 for v in [free, *refs])
        ):
            raise ValueError("Invalid similarity")
        validate(row, old[k][0])
        if not 0 <= row[1] - old[k][1] <= row[2] - old[k][2] <= old[k][2]:
            raise ValueError("Invalid extension")
        modes["all"][k] = row
        if accepted(p, 0, refs[::3]):
            modes["normal"][k] = row
        if p >= 0.9 * free:
            modes["self"][k] = row
        for i in range(3):
            if accepted(p, free, refs[i::3]):
                modes[str(i)][k] = row
    return modes


def comparison(root):
    data = read(root / "normal_parts_paired_detail.json.xz")
    inventory = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    base = baseline(root)[0]
    if data.keys() != base.keys():
        raise ValueError("Incomplete fits")
    selected = {}
    results = {}
    for s, old in base.items():
        modes = replay(old, inventory[s]["screw_bag"]["images"], data[s])
        selected[s] = modes["0"]
        results[s] = {key: summarize(rows) for key, rows in modes.items()}
        results[s]["effect"] = change(old, selected[s])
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
        "detail": results,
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
