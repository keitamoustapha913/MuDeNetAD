"""Compare replacing every strong color warning with requiring broad support."""

import argparse
import json
from pathlib import Path

from .color_distance_results import baselines, verify_live
from .color_majority import prefer_color
from .color_mass_gate_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def alternatives(prior, gate, core):
    peak = compare(prior, gate, core)["peak"]
    strong = peak.copy()
    majority = peak.copy()
    for k, (t, masks) in core["images"].items():
        h, a = masks.get("full", [0, 0])
        b, c = masks.get("quarter", [0, 0])
        validate([t, h, a], t)
        if not 0 <= b - h <= c - a:
            raise ValueError("Full color support escaped proposal")
        if "strong" in gate["images"][k][1]:
            strong[k] = [t, b, c]
            if prefer_color(True, a, c):
                majority[k] = strong[k]
    return {"peak": peak, "strong_override": strong, "majority": majority}


def run(root, live=None):
    colors = read(root / "normal_parts_color_distance_results.json.xz")
    gate = read(root / "normal_parts_color_mass_gate_results.json.xz")
    refits = read(live) if live else None
    if colors.keys() != gate.keys() or (
        live
        and (
            set(refits) != {"42", "7"}
            or any(v.keys() != colors.keys() for v in refits.values())
        )
    ):
        raise ValueError("Incomplete coverage")
    reports = {}
    pooled = {}
    for s, p, route, prior, without in baselines(root):
        rows = alternatives(
            without if route == "repeated" else prior, gate[p], colors[p]["core"]
        )
        if live:
            verify_live(refits[s][p], route, rows["majority"])
        reports.setdefault(s, {})[p] = {m: summarize(v) for m, v in rows.items()}
        for m, v in rows.items():
            pooled.setdefault(s, {}).setdefault(m, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    for s, variants in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in variants.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
