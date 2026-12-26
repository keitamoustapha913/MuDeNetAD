"""Measure component replacement against the shared color majority detector."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import baselines, verify_live
from .color_majority_results import alternatives
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = tuple(
    f"{name}_{factor}"
    for name in ("network", "nearest", "both")
    for factor in (1, 1.5, 2)
)


def replay(prior, data):
    results = {name: prior.copy() for name in MODES}
    results["before"] = prior
    if data == {"layout": None} or (
        data.get("rejected") is True and set(data) == {"layout", "rejected"}
    ):
        return results
    if (
        data["images"].keys() != prior.keys()
        or set(data["limits"]) != {"network", "nearest"}
        or any(not math.isfinite(x) or x < 0 for x in data["limits"].values())
    ):
        raise ValueError("Invalid component coverage or calibration")
    for k, (truth, proposals) in data["images"].items():
        validate(prior[k], truth)
        for name, pair in proposals.items():
            validate([truth, *pair], truth)
            if name not in MODES or not pair[1]:
                raise ValueError("Unknown or empty proposal")
            results[name][k] = [truth, *pair]
        for factor in (1, 1.5, 2):
            for mode in ("network", "nearest"):
                parent = proposals.get(f"{mode}_{factor}", [0, 0])
                for child in (
                    "both_" + str(factor),
                    f"{mode}_{1.5 if factor == 1 else 2}",
                ):
                    h, p = proposals.get(child, [0, 0])
                    if not 0 <= parent[0] - h <= parent[1] - p:
                        raise ValueError("Non-nested component proposals")
    return results


def run(root, archive, live=None):
    colors = read(root / "normal_parts_color_distance_results.json.xz")
    gate = read(root / "normal_parts_color_mass_gate_results.json.xz")
    records = (
        {
            s: {p: read(archive / f"{p}-{s}.json.xz") for p in colors}
            for s in ("42", "7")
        }
        if archive.is_dir()
        else read(archive)
    )
    refits = read(live) if live else None
    for data in (records, refits):
        if data is not None and (
            set(data) != {"42", "7"}
            or any(v.keys() != colors.keys() for v in data.values())
        ):
            raise ValueError("Incomplete fits")
    reports = {}
    pooled = {}
    for s, p, route, prior, without in baselines(root):
        previous = alternatives(
            without if route == "repeated" else prior, gate[p], colors[p]["core"]
        )["majority"]
        variants = replay(previous, records[s][p])
        if live:
            verify_live(refits[s][p], route, variants["nearest_1"])
        reports.setdefault(s, {})[p] = {m: summarize(v) for m, v in variants.items()}
        for name, v in variants.items():
            pooled.setdefault(s, {}).setdefault(name, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    for s, variants in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in variants.items()}
    return records if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_island_appearance_results.json.xz"),
    )
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
