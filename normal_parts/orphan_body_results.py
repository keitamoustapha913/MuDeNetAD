"""Audit body detections and compare ways to challenge a shortage."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .surface_envelope_results import compare as surface
from .verified_pair_results import validate


def compare(prior, record, trigger, signals):
    if record["minimum"] != trigger["minimum"] or record["images"].keys() != {
        k for k, (t, a, b) in trigger["images"].items() if b
    }:
        raise ValueError("Different shortage checks")
    low, high = record["limits"]
    if not math.isfinite(low + high) or min(low, high) < 0:
        raise ValueError("Invalid normal limits")
    rows = {
        name: prior.copy()
        for name in ("before", "low", "mid", "high", "surface", "suppress", "confirmed")
    }
    for k, (t, area, h, p, ends) in record["images"].items():
        validate(prior[k], t)
        validate([t, h, p], t)
        if (
            type(area) is not int
            or area < 0
            or (ends is None) != (area == 0)
            or (not area and p)
        ):
            raise ValueError("Invalid area")
        if ends is not None and (
            len(ends) != 2
            or any(len(e) != 2 or not all(map(math.isfinite, e)) for e in ends)
        ):
            raise ValueError("Invalid endpoints")
        fallback = [t, *signals[k][1].get("global", [0, 0])]
        validate(fallback, t)
        for key, value in [("low", low), ("mid", (low + high) / 2), ("high", high)]:
            if area > value:
                rows[key][k] = [t, h, p]
        if area > (low + high) / 2:
            rows["surface"][k] = fallback if fallback[2] else [t, h, p]
            rows["suppress"][k] = fallback
            intact = trigger["images"][k][2]["intact"][0]
            rows["confirmed"][k] = (
                fallback
                if intact >= trigger["limits"]["intact"][1]
                else rows["surface"][k]
            )
    return rows


def run(root, archive):
    triggers = json.loads(
        (root / "normal_parts_hidden_anchor_results.json").read_text()
    )
    base = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    envelope = json.loads(
        (root / "normal_parts_surface_envelope_results.json").read_text()
    )
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if base.keys() != data.keys():
        raise ValueError("Missing seed")
    out = {}
    for s, products in base.items():
        (mobile,) = [p for p, v in products.items() if v["route"] == "mobile"]
        prior = {
            p: surface(r["images"], envelope[s][p])["global_fallback"]
            for p, r in products.items()
        }
        result = compare(
            prior[mobile], data[s], triggers[s], envelope[s][mobile]["images"]
        )
        out[s] = {}
        for mode, rows in result.items():
            total = {
                k.replace("/", f"/{p}/", 1): v
                for p, values in (prior | {mobile: rows}).items()
                for k, v in values.items()
            }
            out[s][mode] = {
                "mobile": summarize(rows),
                "overall": summarize(total),
                "changed": [k for k, v in rows.items() if v != prior[mobile][k]],
            }
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_orphan_body_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
