"""Audit the patch fallback after the inventory and surface corrections."""

import argparse
import json
from pathlib import Path

from .color_distance_results import verify_live
from .core_surface_results import run as previous
from .evidence_sensitivity import sensitivity
from .interior_memory_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read


def selected(record):
    return record["route"], {
        k: [t, *maps.get("selected", [0, 0])]
        for k, (t, maps) in record["images"].items()
    }


def run(root, live=None, *, return_rows=False):
    base = previous(root, return_rows=True)
    records = read(root / "normal_parts_interior_memory_results.json.xz")
    if records.keys() != base.keys():
        raise ValueError("Incomplete memory fits")
    product = "breakfast_box"
    base["13"] = {
        product: selected(read(root / "normal_parts_core_surface_seed13.json.xz"))
    }
    records["13"] = {
        "median": read(root / "normal_parts_interior_memory_seed13.json.xz")
    }
    checks = read(live) if live else None
    if live and checks.keys() != base.keys():
        raise ValueError("Different integrated fits")
    result = {}
    for s, products in base.items():
        route, prior = products[product]
        if route != "material":
            raise ValueError("Unexpected routing")
        choices = {
            k: compare(prior, v, return_rows=True)["0.95_7_0.5"]
            for k, v in records[s].items()
        }
        rows = choices["median"]
        if live:
            verify_live(checks[s], route, rows)
        updated = {**products, product: (route, rows)}
        if return_rows:
            result[s] = updated
            continue
        result[s] = {
            key: summarize(v) for key, v in {"before": prior, **choices}.items()
        }
        result[s]["sensitivity"] = sensitivity(rows, "structural_anomalies")
        if len(updated) > 1:
            pooled = {
                k.replace("/", f"/{p}/", 1): v
                for p, (_, images) in updated.items()
                for k, v in images.items()
            }
            result[s]["overall"] = summarize(pooled)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
