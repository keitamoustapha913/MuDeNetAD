"""Recount all five products with the selected radial correction."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .edge_progress import comparison as baseline
from .edge_progress import progress as previous
from .fragment_progress import summarize_products
from .radial_results import replay
from .repair_audit import change
from .substance_results import read, summarize
from .warning_cache import verified_masks


def comparison(root):
    data = read(root / "normal_parts_radial_check.json.xz")
    inventory = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    base = baseline(root)[0]
    if data.keys() != base.keys():
        raise ValueError("Missing or unexpected inspector")
    results = {}
    selected = {}
    for s, old in base.items():
        guard = inventory[s]["screw_bag"]["images"]
        if any(not old[k][2] or guard[k][2] for k in data[s]):
            raise ValueError("Ineligible warning")
        options = {
            start: replay(old, data[s], start, 0.6, 40, 2)
            for start in ("42", "7", "13", "31", None)
        }
        rows = options[s]
        results[s] = {
            "effect": change(old, rows),
            "controls": {str(k): summarize(v) for k, v in options.items()},
            "changes": {k: r for k, r in rows.items() if old[k] != r},
        }
        selected[s] = rows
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
        "radial": results,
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
