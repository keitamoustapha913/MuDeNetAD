"""Measure independent surface alarms and their contribution under different fusion policies."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .surface_envelope import prefer_surface
from .verified_pair_results import validate

POLICIES = ("fallback", "priority", "smaller", "tenfold")


def compare(prior, record):
    limits = record["limits"]
    if set(limits) != {"global", "local"} or not all(
        math.isfinite(x) and x >= 0 for x in limits.values()
    ):
        raise ValueError("Invalid surface limits")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete surface coverage")
    rows = {"logical": prior}
    for mode in limits:
        rows[mode] = {}
        for policy in POLICIES:
            rows[mode + "_" + policy] = prior.copy()
    for key, (t, maps) in record["images"].items():
        validate(prior[key], t)
        if not maps.keys() <= limits.keys():
            raise ValueError("Unknown surface method")
        for mode in limits:
            counts = [t, *maps.get(mode, [0, 0])]
            validate(counts, t)
            rows[mode][key] = counts
            for policy in POLICIES:
                if prefer_surface(prior[key][2], counts[2], policy):
                    rows[mode + "_" + policy][key] = counts
    return rows


def run(root, archive):
    base = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    data = (
        {
            s: {
                p: json.loads((archive / f"{s}-{p}.json").read_text()) for p in products
            }
            for s, products in base.items()
        }
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        v.keys() != base[s].keys() for s, v in data.items()
    ):
        raise ValueError("Incomplete evaluation")
    reports = {}
    for s, products in data.items():
        reports[s] = {}
        total = {}
        for p, record in products.items():
            rows = compare(base[s][p]["images"], record)
            reports[s][p] = {name: summarize(values) for name, values in rows.items()}
            for name, values in rows.items():
                total.setdefault(name, {}).update(
                    {key.replace("/", f"/{p}/", 1): v for key, v in values.items()}
                )
        reports[s]["overall"] = {
            name: summarize(values) for name, values in total.items()
        }
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_surface_envelope_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
