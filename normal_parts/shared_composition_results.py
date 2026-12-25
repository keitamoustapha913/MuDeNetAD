"""Audit standalone predictions against saved counts only after inference."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .mass_count_results import run as previous
from .verified_pair_results import validate


def compare(record, reference, logical):
    images = record["images"]
    if images.keys() != reference.keys() or logical.keys() != {
        k for k in images if k.startswith(("good/", "logical_anomalies/"))
    }:
        raise ValueError("Different image coverage")
    for key, counts in images.items():
        validate(counts, reference[key][0])
        if key in logical:
            validate(logical[key], counts[0])
    changes = [k for k, v in logical.items() if images[k] != v]
    return {"route": record["route"], "changed": changes, **summarize(images)}


def run(root, archive):
    reference = json.loads(
        (root / "normal_parts_closed_edges_results.json").read_text()
    )
    logical = previous(
        root, root / "normal_parts_mass_count_results.json", return_rows=True
    )
    data = (
        {
            s: {
                p: json.loads((archive / f"{s}-{p}.json").read_text())
                for p in reference
            }
            for s in logical
        }
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != logical.keys() or any(
        v.keys() != reference.keys() for v in data.values()
    ):
        raise ValueError("Incomplete benchmark")
    reports = {}
    for s, products in data.items():
        reports[s] = {
            p: compare(record, reference[p]["images"], logical[s][p])
            for p, record in products.items()
        }
        reports[s]["overall"] = summarize(
            {
                f"{group}/{p}/{i}": row
                for p, r in products.items()
                for key, row in r["images"].items()
                for group, i in [key.split("/")]
            }
        )
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_shared_composition_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
