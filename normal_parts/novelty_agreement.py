"""Check whether two independent local scoring methods raise an image alarm."""

import json
from pathlib import Path

from .inventory_texture_results import previous, read
from .logical_scan_results import summarize
from .paired_novelty_results import compare


def agreement(prior, first, second):
    a = compare(prior, first)
    b = compare(prior, second)
    result = {"before": prior}
    for name, masks, check in (("aligned", a, b), ("network", b, a)):
        for fraction in (0.5, 1.0):
            key = f"fallback_any_{fraction}"
            result[f"{name}_{fraction}"] = {
                k: row if check["fallback_any_0.5"][k][2] else prior[k]
                for k, row in masks[key].items()
            }
    return result


def run(root):
    base = previous(
        root,
        root / "normal_parts_masked_outline_results.json.xz",
        "larger_extended",
        return_rows=True,
    )
    records = [
        read(root / f"normal_parts_{name}_results.json.xz")
        for name in ("aligned_novelty", "landmark_denoise")
    ]
    if any(record.keys() != base.keys() for record in records):
        raise ValueError("Missing seeds")
    result = {}
    for seed, products in base.items():
        result[seed] = {}
        expected = {p for p, (route, _) in products.items() if route == "context"}
        if any(record[seed].keys() != expected for record in records):
            raise ValueError("Changed context coverage")
        for p in sorted(expected):
            variants = agreement(products[p][1], *(r[seed][p] for r in records))
            result[seed][p] = {name: summarize(rows) for name, rows in variants.items()}
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False))
