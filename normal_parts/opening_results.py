"""Measure blocked-opening proposals and their effect on previously silent photos."""

import json
from pathlib import Path

from .fragment_search_results import compare as variants
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def evaluate(root):
    base = read(root / "normal_parts_spatial_tip_live.json.xz")
    if set(base) != {"42", "7"}:
        raise ValueError("Incomplete inventory reference")
    out = {}
    for name in ("plain", "hard", "repeated"):
        fits = read(root / f"normal_parts_opening_{name}.json.xz")
        if fits.keys() != base.keys():
            raise ValueError("Incomplete opening fits")
        out[name] = {}
        for seed, record in fits.items():
            prior = base[seed]["images"]
            result = out[name][seed] = {"training": record["training"]}
            for mode, new in variants(prior, record).items():
                if mode.endswith("_1"):
                    result[mode] = {
                        "changes": compare(prior, new),
                        "scores": summarize(new),
                        "effect": change(prior, new),
                    }
    return out


def replay(old, stage, method, reference=None):
    inspect(old, stage)
    new = old.copy()
    for k, (t, maps) in stage["images"].items():
        raw = maps.get("raw", [0, 0])
        if reference is not None and raw != reference["images"][k][1].get(
            "val_peak_1", [0, 0]
        ):
            raise ValueError("Changed opening prediction")
        for h, p in maps.values():
            if not 0 <= raw[0] - h <= raw[1] - p:
                raise ValueError("Evidence check enlarged original warning")
        if not old[k][2] and method in maps:
            new[k] = [t, *maps[method]]
    return new


def check(root):
    base = read(root / "normal_parts_spatial_tip_live.json.xz")
    original = read(root / "normal_parts_opening_hard.json.xz")
    fits = read(root / "normal_parts_opening_evidence.json.xz")
    if (
        set(fits) != {"42", "7", "13", "31"}
        or set(base) != {"42", "7"}
        or original.keys() != base.keys()
    ):
        raise ValueError("Expected four opening fits and two inventory runs")
    result = {}
    for s, record in base.items():
        old = record["images"]
        result[s] = {}
        for seed, stage in fits.items():
            runs = result[s][seed] = {}
            methods = ["raw"] + [
                f"{metric}_{q}"
                for q in ("95", "99", "max")
                for metric in ("brightness", "spread", "detail", "majority")
            ]
            for method in methods:
                rows = replay(old, stage, method, original.get(seed))
                runs[method] = {
                    "scores": summarize(rows),
                    "changes": compare(old, rows),
                }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {"training": evaluate(Path(".")), "evidence": check(Path("."))},
            allow_nan=False,
        )
    )
