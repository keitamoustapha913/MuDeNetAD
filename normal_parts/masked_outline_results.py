"""Measure silhouette gap masks alone or after mobile component checks."""

import argparse
import json
import math
from pathlib import Path

from .color_distance_results import verify_live
from .island_refit_results import expected_rows
from .logical_scan_results import summarize
from .magnified_parts_results import compare as enlargement
from .masked_outline import eligible
from .patch_balance_results import read
from .verified_pair_results import validate

METHODS = ("stat", "learned", "confirmed")
SIZES = ("joint", "grow5", "grow9")
MODES = tuple(f"{m}_{size}" for m in METHODS for size in SIZES)


def compare(prior, record):
    limits = record["limits"]
    if not all(
        math.isfinite(limits[k]) and 0 <= limits[k] <= 1.1
        for k in ("coverage", "stable")
    ):
        raise ValueError("Invalid normal support")
    rows = {name: prior.copy() for key in MODES for name in (key, "fallback_" + key)}
    rows["before"] = prior
    if eligible(limits) != ("images" in record):
        raise ValueError("Missing or unexpected silhouette fit")
    if "images" not in record:
        return rows
    if record["images"].keys() != prior.keys():
        raise ValueError("Incomplete test set")
    for mode in METHODS[:2]:
        if set(limits[mode]) != {"raw", "scaled"} or any(
            not math.isfinite(x) or x < 0 for x in limits[mode].values()
        ):
            raise ValueError("Invalid depth calibration")
    for k, (truth, proposals) in record["images"].items():
        validate(prior[k], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if key not in MODES or pair[1] == 0:
                raise ValueError("Unexpected silhouette proposal")
            rows[key][k] = [truth, *pair]
            if prior[k][2] == 0:
                rows["fallback_" + key][k] = [truth, *pair]
        for mode in METHODS:
            h = p = 0
            for size in SIZES:
                pair = proposals.get(f"{mode}_{size}", [0, 0])
                a, b = pair
                if not 0 <= a - h <= b - p:
                    raise ValueError("Non-nested dilation")
                if (
                    mode == "confirmed"
                    and b
                    and (
                        pair != proposals.get(f"learned_{size}")
                        or f"stat_{size}" not in proposals
                    )
                ):
                    raise ValueError("Missing statistical support")
                h, p = a, b
    return rows


def run(root, archive, policy=None, live=None, *, return_rows=False):
    if live and policy != "larger_extended":
        raise ValueError("Integrated comparison requires larger_extended")
    refits = read(live) if live else None
    checked = {}
    records = {} if archive.is_dir() else read(archive)
    if policy:
        paired = read(root / "normal_parts_magnified_pair_results.json.xz")
        first = read(root / "normal_parts_magnified_parts_results.json.xz")
    composition = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    colors = read(root / "normal_parts_color_mass_gate_results.json.xz")
    reports = {}
    selected = {}
    pooled = {}
    for s, p, route, modes in expected_rows(root):
        previous = modes.get("detail", modes["island"])
        if policy and route == "mobile":
            previous = enlargement(
                previous, paired[s][p], paired=True, reference=first[s][p]
            )[policy]
        if archive.is_dir():
            records.setdefault(s, {})[p] = read(archive / f"{p}-{s}.json.xz")
        variants = compare(previous, records[s][p])
        logical = composition[s][p]["images"]
        palette = colors[p]["images"]
        if previous.keys() != logical.keys() or previous.keys() != palette.keys():
            raise ValueError("Missing prior alarms")
        for key, (t, _, _) in previous.items():
            validate(logical[key], t)
            if palette[key][0] != t:
                raise ValueError("Changed color reference")
        for m in MODES:
            variants["protect_" + m] = {
                k: previous[k]
                if (
                    "peak" in palette[k][1]
                    or (logical[k][2] and logical[k][2] == previous[k][2])
                )
                else v
                for k, v in variants[m].items()
            }
        if live and (route == "mobile" or eligible(records[s][p]["limits"])):
            verify_live(refits[s][p], route, variants["protect_stat_grow9"])
            checked.setdefault(s, set()).add(p)
        selected.setdefault(s, {})[p] = (route, variants["protect_stat_grow9"])
        reports.setdefault(s, {})[p] = {m: summarize(v) for m, v in variants.items()}
        for name, v in variants.items():
            pooled.setdefault(s, {}).setdefault(name, {}).update(
                {k.replace("/", f"/{p}/", 1): c for k, c in v.items()}
            )
    if records.keys() != reports.keys() or any(
        v.keys() != reports[s].keys() for s, v in records.items()
    ):
        raise ValueError("Unexpected test coverage")
    if live and (not checked or checked != {s: set(v) for s, v in refits.items()}):
        raise ValueError("Unexpected integrated coverage")
    if return_rows:
        return selected
    for s, variants in pooled.items():
        reports[s]["overall"] = {m: summarize(v) for m, v in variants.items()}
    return records if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_masked_outline_results.json.xz"),
    )
    parser.add_argument("--policy")
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.policy, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
