"""Audit within-component alternatives and reuse inactive product predictions."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import baselines
from .color_majority_results import alternatives
from .island_appearance_results import replay
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = (
    "nearest_local",
    "network_local",
    "nearest_expand",
    "network_expand",
    "agreement",
    "supported",
)


def compare(prior, base, detail):
    before = replay(prior, base)["nearest_1"]
    result = {name: prior.copy() for name in (*MODES, "fallback")}
    result["before"] = before
    if "images" not in base:
        if detail is not None:
            raise ValueError("Unexpected detail fit")
        return result
    if (
        not detail
        or detail["layout"] != base["layout"]
        or detail["images"].keys() != prior.keys()
    ):
        raise ValueError("Missing or changed component observations")
    if set(detail["limits"]) != {"network", "nearest"} or any(
        not math.isfinite(x) or x < 0 for x in detail["limits"].values()
    ):
        raise ValueError("Invalid normal calibration")
    for k, (truth, proposals) in detail["images"].items():
        validate(prior[k], truth)
        for name, pair in proposals.items():
            validate([truth, *pair], truth)
            if name not in MODES or pair[1] == 0:
                raise ValueError("Unexpected detail prediction")
            result[name][k] = [truth, *pair]
        active = "nearest_1" in base["images"][k][1]
        if any((n + "_local" in proposals) != active for n in ("nearest", "network")):
            raise ValueError("Changed original component selection")
        if active:
            if any(
                proposals.get(m) != proposals["nearest_local"]
                for m in ("agreement", "supported")
            ):
                raise ValueError("Changed local warning")
        elif "agreement" in proposals and (
            "network_expand" not in proposals
            or proposals["agreement"] != proposals.get("nearest_expand")
        ):
            raise ValueError("Agreement without two predictions")
        if not active and "supported" in proposals:
            h, a = proposals["supported"]
            b, c = proposals.get("nearest_expand", [0, 0])
            if "network_expand" not in proposals or not 0 <= b - h <= c - a:
                raise ValueError("Invalid supported mask")
        if active or not prior[k][2]:
            result["fallback"][k] = result["agreement"][k]
    return result


def run(root, archive):
    colors = read(root / "normal_parts_color_distance_results.json.xz")
    gate = read(root / "normal_parts_color_mass_gate_results.json.xz")
    base = read(root / "normal_parts_island_appearance_results.json.xz")
    active = {
        s: {p for p, v in products.items() if "images" in v}
        for s, products in base.items()
    }
    records = (
        {
            s: {p: read(archive / f"{p}-{s}.json.xz") for p in names}
            for s, names in active.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    if {s: set(v) for s, v in records.items()} != active:
        raise ValueError("Changed active product set")
    reports = {}
    pooled = {}
    for s, p, route, prior, without in baselines(root):
        previous = alternatives(
            without if route == "repeated" else prior, gate[p], colors[p]["core"]
        )["majority"]
        variants = compare(previous, base[s][p], records[s].get(p))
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
        default=Path("normal_parts_island_detail_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
