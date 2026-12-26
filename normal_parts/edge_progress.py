"""Audit protected inventory decisions and verify two complete mobile fits."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .edge_band_results import variants
from .fragment_progress import summarize_products
from .repair_audit import change
from .strip_progress import comparison as baseline
from .strip_progress import progress as previous
from .substance_results import read, summarize
from .verified_pair_results import validate
from .warning_cache import verified_masks


def protect(old, proposed, inventory):
    if not old.keys() == proposed.keys() == inventory.keys():
        raise ValueError("Unpaired predictions")
    rows = {}
    for key, row in old.items():
        validate(inventory[key], row[0])
        validate(proposed[key], row[0])
        rows[key] = row if inventory[key][2] else proposed[key]
    return rows


def comparison(root):
    trials = read(root / "normal_parts_edge_trials.json.xz")
    inventory = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    base = baseline(root)[0]
    if set(trials) != {"42", "7", "13", "31", "raw", "votes"} or any(
        data.keys() != base.keys() for data in trials.values()
    ):
        raise ValueError("Incomplete boundary trials")
    selected, reports = {}, {}
    for seed, old in base.items():
        guard = inventory[seed]["screw_bag"]
        if guard["route"] != "mobile":
            raise ValueError("Unexpected inventory route")
        reports[seed] = {}
        for start, data in trials.items():
            if start == "raw":
                continue
            vote = start == "votes"
            widths = (2, 4, 7, 10) if vote else (2, 4, 7)
            levels = (0.0, 0.333, 0.6) if vote else (0.5, 0.75, 0.9, 0.95)
            labels = [f"{w}_{v}" for w in widths for v in levels]
            for key, row in data[seed].items():
                expected = {
                    f"{w}_{v}"
                    for w in widths
                    for v in levels
                    if trials["raw"][seed][key][str(w)][0] != old[key]
                    or trials["raw"][seed][key][str(w)][1] != old[key]
                }
                if row.keys() != expected:
                    raise ValueError("Missing or unexpected boundary proposals")
            options = variants(old, data[seed], labels)
            name = "2_0.333" if vote else "2_0.95"
            rows = protect(old, options[name]["full"], guard["images"])
            reports[seed][start] = summarize(rows)
            if start == seed:
                selected[seed] = rows
                reports[seed]["effect"] = change(old, rows)
    return selected, reports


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
        "edge": results,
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
