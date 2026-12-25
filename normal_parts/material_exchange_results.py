"""Audit predicted exchanges and apply the same mask choice to every split."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .material_exchange import choose
from .verified_pair_results import validate

METHODS = (
    "neural",
    "reciprocal",
    "agreement",
    "partial",
    "bidirectional",
    "calibrated",
)
EXTENTS = ("whole", "visible", "union")


def compare(prior, record):
    if prior.keys() != record["images"].keys():
        raise ValueError("Different photo coverage")
    limits = record["limits"]
    pairs = record["pairs"]
    if (
        not pairs
        or len(limits) != len(pairs)
        or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in limits)
    ):
        raise ValueError("Invalid pair limits")
    rows = {"before": prior}
    for method in METHODS:
        for extent in EXTENTS:
            rows[method + "_" + extent] = prior.copy()
    for k, (t, options) in record["images"].items():
        validate(prior[k], t)
        candidates = {}
        for index, (scores, masses, maps) in options.items():
            i = int(index)
            if (
                not 0 <= i < len(pairs)
                or len(scores) != 3
                or not all(map(math.isfinite, scores))
                or set(maps) != set(EXTENTS)
            ):
                raise ValueError("Invalid candidate")
            for h, p in maps.values():
                validate([t, h, p], t)
            candidates[i] = (scores, limits[i], masses, maps)
        for method in METHODS:
            selected = choose(candidates, method)
            if selected is not None:
                for extent, (h, p) in candidates[selected][3].items():
                    rows[method + "_" + extent][k] = [t, h, p]
    return rows


def run(root, archive):
    base = json.loads((root / "normal_parts_body_refit_results.json").read_text())
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if base.keys() != data.keys():
        raise ValueError("Missing seed")
    out = {}
    for s, products in base.items():
        (name,) = [p for p, v in products.items() if v["route"] == "material"]
        prior = {p: r["images"] for p, r in products.items()}
        result = compare(prior[name], data[s])
        out[s] = {}
        for mode, rows in result.items():
            total = {
                k.replace("/", f"/{p}/", 1): v
                for p, values in (prior | {name: rows}).items()
                for k, v in values.items()
            }
            out[s][mode] = {
                "material": summarize(rows),
                "overall": summarize(total),
                "changed": [k for k, v in rows.items() if v != prior[name][k]],
            }
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_material_exchange_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
