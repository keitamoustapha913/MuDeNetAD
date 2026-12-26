"""Combine the verified mobile refits with unchanged results for other routes."""

import json
from pathlib import Path

from .fragment_search_results import run
from .logical_scan_results import summarize
from .paired_errors import compare
from .region_repair_results import run as previous


def verified_rows(root):
    base = previous(
        root, root / "normal_parts_region_repair_live.json.xz", return_rows=True
    )
    mobile = run(
        root, root / "normal_parts_fragment_search_live.json.xz", return_rows=True
    )
    results = {}
    for s, rows in mobile.items():
        products = base[s]
        if (
            len(products) != 5
            or sum(route == "mobile" for route, _ in products.values()) != 1
        ):
            raise ValueError("Unexpected product coverage")
        results[s] = {}
        for product, (route, prior) in products.items():
            data = rows if route == "mobile" else prior
            if {k: v[0] for k, v in prior.items()} != {
                k: v[0] for k, v in data.items()
            }:
                raise ValueError("Changed evaluation images")
            results[s][product] = data
    return results


def summarize_products(records):
    reports = {}
    pooled = {}
    for s, products in records.items():
        reports[s] = {}
        pooled[s] = {}
        for product, data in products.items():
            reports[s][product] = summarize(data)
            pooled[s].update(
                {k.replace("/", f"/{product}/", 1): v for k, v in data.items()}
            )
        reports[s]["overall"] = summarize(pooled[s])
        reports[s]["passes"] = sum(
            reports[s][p][g]["passed"]
            for p in products
            for g in ("logical_anomalies", "structural_anomalies", "combined")
        )
    reports["shared"] = compare(pooled, "structural_anomalies")
    return reports


def progress(root):
    return summarize_products(verified_rows(root))


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
