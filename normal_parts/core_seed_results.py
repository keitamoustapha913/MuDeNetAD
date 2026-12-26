"""Measure fit variability on a further initialization using the same photographs."""

import json
from pathlib import Path

from .evidence_sensitivity import sensitivity
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def compare(reference, record):
    if (
        record["route"] != reference["route"]
        or record["images"].keys() != reference["images"].keys()
    ):
        raise ValueError("Changed routing or image list")
    result = {}
    for mode in ("before", "selected"):
        rows = {}
        for k, (truth, maps) in record["images"].items():
            counts = [truth, *maps.get(mode, [0, 0])]
            validate(counts, reference["images"][k][0])
            rows[k] = counts
        result[mode] = summarize(rows)
        result[mode]["sensitivity"] = sensitivity(rows, "structural_anomalies")
    return result


def run(root):
    live = read(root / "normal_parts_core_surface_live.json.xz")
    extra = read(root / "normal_parts_core_surface_seed13.json.xz")
    reference = live["42"]["breakfast_box"]
    return {
        s: compare(reference, d)
        for s, d in {
            **{k: v["breakfast_box"] for k, v in live.items()},
            "13": extra,
        }.items()
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False))
