"""Verify rotated matches and conditional surface refinement separately."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .spin import prefer_turn
from .tint_results import run as previous
from .verified_pair_results import validate

MODES = (
    "before",
    "single",
    "alternative",
    "turn",
    "reverse",
    "tight",
    "unconditional",
    "selected",
    "refined",
)


def inspect(record, prior):
    if record["images"].keys() != prior.keys():
        raise ValueError("Incomplete orientation comparison")
    limits = record["limits"]
    low, gain = np.asarray(limits["minimum"]), np.asarray(limits["gain"])
    if (
        low.ndim != 1
        or not low.size
        or low.shape != gain.shape
        or not np.isfinite([low, gain]).all()
        or (low <= 0).any()
        or (low > 1).any()
        or (gain < 0).any()
    ):
        raise ValueError("Invalid normal match scores")
    for k, (truth, masks) in record["images"].items():
        validate(prior[k], truth)
        for key, pair in masks.items():
            validate([truth, *pair], prior[k][0])
            if (
                key
                not in {
                    "normal_turn",
                    "relative_turn",
                    "normal_reverse",
                    "relative_reverse",
                }
                or not pair[1]
            ):
                raise ValueError("Invalid rotated prediction")
            if key.startswith("normal"):
                h, p = pair
                a, b = masks.get(key.replace("normal", "relative"), [0, 0])
                if not 0 <= a - h <= b - p:
                    raise ValueError("Inconsistent match thresholds")


def compare(prior, records, components, surface):
    if records.keys() != {"single", "alternative", "refined"} or any(
        m.keys() != prior.keys() for m in (components, surface)
    ):
        raise ValueError("Missing comparison")
    for record in records.values():
        inspect(record, prior)
    rows = {name: prior.copy() for name in MODES}
    for k, (t, _, p) in prior.items():
        validate(components[k], t)
        if surface[k][0] != t:
            raise ValueError("Different truth area")
        maps = surface[k][1]
        for pair in maps.values():
            validate([t, *pair], t)
        tight = maps.get("tight")
        # A count match is necessary but may not establish identical masks.
        # The integrated inspector checks pixel equality before switching.
        candidate = maps.get("wide") == prior[k][1:] and tight and 0 < tight[1] < p
        for mode in MODES[1:]:
            source = mode if mode in records else "alternative"
            proposals = records[source]["images"][k][1]
            rotated = proposals.get(
                "normal_reverse" if mode == "reverse" else "normal_turn"
            )
            if (
                mode != "tight"
                and rotated
                and (mode in ("single", "alternative") or prefer_turn(p, rotated[1]))
            ):
                rows[mode][k] = [t, *rotated]
            elif candidate and (
                mode == "unconditional"
                or (mode in ("tight", "selected", "refined") and not components[k][2])
            ):
                rows[mode][k] = [t, *tight]
    return rows


def run(root, live=None, *, return_rows=False):
    base = previous(root, root / "normal_parts_tint_live.json.xz", return_rows=True)
    records = read(root / "normal_parts_spin_results.json.xz")
    active = read(root / "normal_parts_imprint_live.json.xz")
    components = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    surface = read(root / "normal_parts_variant_residual_results.json.xz")
    checks = read(live) if live else None
    if records.keys() != base.keys() or (live and checks.keys() != base.keys()):
        raise ValueError("Different seeds")
    result = {}
    for s, products in base.items():
        if records[s].keys() != active[s].keys() or (
            live and checks[s].keys() != active[s].keys()
        ):
            raise ValueError("Different active fits")
        pooled = {name: {} for name in MODES}
        result[s] = {}
        for p, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if p in active[s]:
                variants = compare(
                    prior,
                    records[s][p],
                    components[s][p]["images"],
                    surface[s][p]["grouped"]["images"],
                )
                if live:
                    verify_live(checks[s][p], route, variants["selected"])
            if return_rows:
                result[s][p] = route, variants["selected"]
                continue
            result[s][p] = {name: summarize(rows) for name, rows in variants.items()}
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        if not return_rows:
            result[s]["overall"] = {
                name: summarize(rows) for name, rows in pooled.items()
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    result = run(Path("."), args.live, return_rows=args.sensitivity)
    if args.sensitivity:
        from .evidence_sensitivity import sensitivity

        result = {
            s: {
                p: sensitivity(rows, "structural_anomalies")
                for p, (_, rows) in products.items()
            }
            for s, products in result.items()
        }
    print(json.dumps(result, allow_nan=False))
