"""Pair whole photographs to measure uncertainty in structural improvements."""

import json
from pathlib import Path

import numpy as np

from .image_bootstrap import interval, scores, weights
from .paired_errors import compare
from .patch_balance_results import read
from .region_repair_results import run
from .verified_pair_results import validate


def change(prior, rows, *, draws=5000, seed=42):
    if prior.keys() != rows.keys():
        raise ValueError("Unmatched test images")
    rng = np.random.default_rng(seed)
    keys = []
    blocks = []
    for group in ("good", "structural_anomalies"):
        images = sorted(k for k in rows if k.startswith(group + "/"))
        for k in images:
            validate(rows[k], prior[k][0])
            if (group == "good") != (rows[k][0] == 0):
                raise ValueError("Unexpected foreground count")
        keys.extend(images)
        blocks.append(weights(len(images), draws, rng))
    multiplicity = np.hstack(blocks).astype(float)

    def sample(data):
        return scores(
            [(data[k][1], data[k][2], data[k][0]) for k in keys], multiplicity
        )

    old, old_mean = sample(prior)
    new, new_mean = sample(rows)
    return {
        "pooled_change_points": interval(100 * (new - old)),
        "mean_change_points": interval(100 * (new_mean - old_mean)),
        "above_target": float((new > 0.85).mean()),
        "recovered": sum(prior[k][1] == 0 < rows[k][1] for k in keys),
        "lost": sum(rows[k][1] == 0 < prior[k][1] for k in keys),
    }


def audit(root, live):
    data = run(root, live, return_rows=True)
    base = read(root / "normal_parts_overhang_live.json.xz")
    previous = read(root / "normal_parts_texture_live.json.xz")
    extra = read(root / "normal_parts_core_surface_seed13.json.xz")
    report = {}
    for product in data["42"]:
        pairs = {s: data[s][product][1] for s in ("42", "7")}
        report[product] = {"shared": compare(pairs, "structural_anomalies")}
        for s, products in data.items():
            if product not in products:
                continue
            route, rows = products[product]
            if route not in ("material", "mobile"):
                continue
            if s == "13":
                prior = {
                    k: [t, *m.get("before", [0, 0])]
                    for k, (t, m) in extra["images"].items()
                }
            else:
                prior = (base if route == "material" else previous)[s][product][
                    "images"
                ]
            report[product][s] = change(prior, rows)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path("."), Path("normal_parts_region_repair_live.json.xz")),
            allow_nan=False,
        )
    )
