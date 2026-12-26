"""Audit agreement with the previous color masks and test stricter evidence."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import baselines, verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

MODES = ("visible", "mass", "double", "peak", "strong")


def compare(prior, record, core):
    if prior.keys() != record["images"].keys() or prior.keys() != core["images"].keys():
        raise ValueError("Missing color evidence")
    limits = record["limits"]
    if (
        limits["color"] != core["limits"]["1.0"]
        or not math.isfinite(limits["mass"])
        or limits["mass"] < 0
    ):
        raise ValueError("Changed normal calibration")
    variants = {m: prior.copy() for m in MODES}
    variants["before"] = prior
    for k, (t, proposals) in record["images"].items():
        validate(prior[k], t)
        old, colors = core["images"][k]
        original = colors.get("quarter")
        if (
            t != old
            or original != proposals.get("visible")
            or not proposals.keys() <= set(MODES)
        ):
            raise ValueError("Underlying color mask changed")
        if ("double" in proposals and "mass" not in proposals) or (
            "strong" in proposals and "peak" not in proposals
        ):
            raise ValueError("Missing weaker threshold")
        for m, pair in proposals.items():
            validate([t, *pair], t)
            if pair != original:
                raise ValueError("Different proposal")
            if not prior[k][2]:
                variants[m][k] = [t, *pair]
    return variants


def run(root, archive, live=None):
    base = read(root / "normal_parts_color_distance_results.json.xz")
    data = (
        {p: read(archive / f"{p}.json.xz") for p in base}
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys():
        raise ValueError("Missing product")
    refits = read(live) if live else None
    if live and (
        set(refits) != {"42", "7"}
        or any(v.keys() != base.keys() for v in refits.values())
    ):
        raise ValueError("Incomplete integrated runs")
    reports = {}
    pooled = {}
    for s, p, route, prior, without in baselines(root):
        variants = compare(
            without if route == "repeated" else prior, data[p], base[p]["core"]
        )
        if live:
            verify_live(refits[s][p], route, variants["peak"])
        reports.setdefault(s, {})[p] = {
            m: summarize(rows) for m, rows in variants.items()
        }
        for name, v in variants.items():
            pooled.setdefault(s, {}).setdefault(name, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    for s, options in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in options.items()}
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_color_mass_gate_results.json.xz"),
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
