"""Audit excess texture alerts over the five-product silhouette experiment."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .masked_outline_results import run as previous
from .patch_balance_results import read
from .verified_pair_results import validate

SOURCES = tuple(
    f"{mode}_{i}" for mode in ("rank", "neural", "combined") for i in range(2)
)
MODES = tuple(k + suffix for k in SOURCES for suffix in ("", "_closed"))


def compare(prior, record):
    rows = {
        name: prior.copy()
        for key in MODES
        for name in (key, "fallback_" + key, "larger_" + key)
    }
    rows["before"] = prior
    if record is None:
        return rows
    limits = record["limits"]
    if set(limits) != {*SOURCES, "cutoffs"} or not all(
        type(limits[k]) is int and limits[k] >= 0 for k in SOURCES
    ):
        raise ValueError("Invalid normal texture limits")
    a, b = limits["cutoffs"]
    if not (math.isfinite(b) and 0 <= a <= b <= 255):
        raise ValueError("Invalid contrast cutoffs")
    if record["images"].keys() != prior.keys():
        raise ValueError("Incomplete evaluation")
    for k, (truth, proposals) in record["images"].items():
        validate(prior[k], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if (
                key not in MODES
                or pair[1] == 0
                or (
                    key.removesuffix("_closed") + "_closed" not in proposals
                    or key.removesuffix("_closed") not in proposals
                )
            ):
                raise ValueError("Invalid texture mask comparison")
            rows[key][k] = [truth, *pair]
            if not prior[k][2]:
                rows["fallback_" + key][k] = [truth, *pair]
            if pair[1] > prior[k][2]:
                rows["larger_" + key][k] = [truth, *pair]
    return rows


def report(
    root,
    archive,
    active,
    evaluate,
    live=None,
    *,
    include_texture=False,
    selected="fallback_neural_0",
):
    base = previous(
        root,
        root / "normal_parts_masked_outline_results.json.xz",
        "larger_extended",
        return_rows=True,
    )
    if include_texture:
        texture = read(root / "normal_parts_inventory_texture_results.json.xz")
        if texture.keys() != base.keys():
            raise ValueError("Incomplete texture seeds")
        for seed, products in base.items():
            if texture[seed].keys() != {
                p for p, (route, _) in products.items() if route == "mobile"
            }:
                raise ValueError("Incomplete texture coverage")
            for p, record in texture[seed].items():
                route, prior = products[p]
                products[p] = (route, compare(prior, record)["fallback_neural_0"])
    records = (
        {
            s: {
                p: read(archive / f"{p}-{s}.json.xz")
                for p, (route, _) in products.items()
                if active is None or route == active
            }
            for s, products in base.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != records.keys():
        raise ValueError("Changed seeds")
    refits = read(live) if live else None
    if live and (
        refits.keys() != records.keys()
        or any(refits[s].keys() != records[s].keys() for s in records)
    ):
        raise ValueError("Unexpected integrated coverage")
    reports = {}
    for s, products in base.items():
        if set(records[s]) != {
            p for p, (route, _) in products.items() if active is None or route == active
        }:
            raise ValueError("Changed active products")
        reports[s] = {}
        pooled = {}
        for p, (route, prior) in products.items():
            record = records[s].get(p)
            if (active is None or route == active) and record is None:
                raise ValueError("Missing active predictions")
            variants = evaluate(prior, record)
            if live and route == active:
                verify_live(refits[s][p], route, variants[selected])
            reports[s][p] = {m: summarize(v) for m, v in variants.items()}
            for name, v in variants.items():
                pooled.setdefault(name, {}).update(
                    {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
                )
        reports[s]["overall"] = {m: summarize(v) for m, v in pooled.items()}
    return records if archive.is_dir() else reports


def run(root, archive, live=None):
    return report(root, archive, "mobile", compare, live)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_inventory_texture_results.json.xz"),
    )
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
