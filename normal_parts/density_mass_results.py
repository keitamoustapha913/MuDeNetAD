"""Cross four density fits with the two verified material inspectors."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .contrast_results import replay
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def variants(old, stage):
    inspect(old, stage)
    modes = {
        f"{w}_{rule}_{q}"
        for w in (1, 3, 7)
        for rule in ("mass", "both")
        for q in (0, 0.25, 0.5)
    }
    for _, maps in stage["images"].values():
        if maps.keys() - modes:
            raise ValueError("Unexpected density proposals")
        for w in (1, 3, 7):
            for q in (0, 0.25, 0.5):
                h, p = maps.get(f"{w}_both_{q}", [0, 0])
                a, b = maps.get(f"{w}_mass_{q}", [0, 0])
                if not 0 <= a - h <= b - p:
                    raise ValueError("Peak test expanded the proposal")
    return {m: replay(old, stage, m, fallback=True) for m in sorted(modes)}


def evaluate(root):
    products, _ = verified_rows(root)
    fits = read(root / "normal_parts_density_mass.json.xz")
    earlier = read(root / "normal_parts_spatial_density.json.xz")["breakfast_box"]
    if set(fits) != {"42", "7", "13", "31"} or products.keys() != earlier.keys():
        raise ValueError("Incomplete fits")
    for s, record in earlier.items():
        if any(fits[s]["limits"][k] != v for k, v in record["limits"].items()):
            raise ValueError("Calibration changed")
    result = {}
    for s, rows in products.items():
        old = rows["breakfast_box"]
        result[s] = {}
        for seed, stage in fits.items():
            result[s][seed] = {
                mode: {"scores": summarize(new), "changes": compare(old, new)}
                for mode, new in variants(old, stage).items()
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
