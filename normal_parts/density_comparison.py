"""Pair the same normal-patch model with verified warnings on all five products."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .contrast_results import replay
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def evaluate(root, *, spatial=False):
    products, _ = verified_rows(root)
    bags = read(root / "normal_parts_trim_live.json.xz")
    others = read(root / "normal_parts_density_other.json.xz")
    scans = others | {"screw_bag": read(root / "normal_parts_patch_density.json.xz")}
    if spatial:
        calibrated = read(root / "normal_parts_spatial_density.json.xz")
        if calibrated.keys() != scans.keys():
            raise ValueError("Missing calibrated products")
        for product, records in scans.items():
            for seed, record in records.items():
                if calibrated[product][seed]["raw_limits"] != record["limits"]:
                    raise ValueError(f"Different base network at {product}/{seed}")
        scans = calibrated
    if set(products) != {"42", "7"} or any(
        d.keys() != products.keys() for d in [bags, *scans.values()]
    ):
        raise ValueError("Missing density fits")
    result = {}
    for seed, rows in products.items():
        rows["screw_bag"] = bags[seed]["images"]
        if len(rows) != 5 or rows.keys() != scans.keys():
            raise ValueError("Missing products")
        result[seed] = {}
        for product, prior in rows.items():
            report = scans[product][seed]
            inspect(prior, report)
            runs = result[seed][product] = {"base": summarize(prior)}
            for w in (1, 3, 7):
                for q in (0, 0.5, 1):
                    name = f"{w}_{q}"
                    new = replay(prior, report, name, fallback=True)
                    runs[name] = {
                        "scores": summarize(new),
                        "changes": compare(prior, new),
                    }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                mode: evaluate(Path("."), spatial=mode == "spatial")
                for mode in ("raw", "spatial")
            },
            allow_nan=False,
        )
    )
