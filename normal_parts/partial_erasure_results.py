"""Compare missing-fragment masks with the existing repeated inventory stage."""

import argparse
import json
import math
from pathlib import Path

from .fine_surface_results import evaluate
from .logical_scan_results import summarize
from .patch_balance_results import read
from .recolored_parts_results import evaluate as audit_surplus
from .verified_pair_results import validate

MODES = ("region", "hidden", "positive", "one", "two")


def restricted(prior, raw, record):
    if (
        record["images"].keys() != prior.keys()
        or record["limits"] != raw["limits"]
        or not math.isfinite(record["limit"])
        or not 0 < record["limit"] < 1
    ):
        raise ValueError("Incompatible calibration or coverage")
    out = {m: prior.copy() for m in MODES}
    for k, (t, options) in record["images"].items():
        validate(prior[k], t)
        if not options.keys() <= set(MODES):
            raise ValueError("Unknown restricted proposal")
        parents = {"region": raw["images"][k][1].get("0.9", (0, 0))}
        for m, parent in zip(
            MODES, ("region", "region", "region", "positive", "one"), strict=True
        ):
            h, p = options.get(m, (0, 0))
            validate([t, h, p], t)
            a, b = parents.get(parent, (0, 0))
            if not 0 <= a - h <= b - p:
                raise ValueError("Mask extends beyond original proposal")
            parents[m] = (h, p)
            if p and not prior[k][2]:
                out[m][k] = [t, h, p]
    return out


def verify_refit(record, baseline, expected):
    if record != {**baseline, "images": expected}:
        changed = [k for k in expected if record["images"].get(k) != expected[k]]
        raise ValueError(
            f"Different integrated counts or routing: {len(changed)} changed images, first {changed[:5]}"
        )


def run(root, archive, gated=False, live=None):
    if live is not None and not gated:
        raise ValueError("Live erasure detector requires gated evidence")
    base = read(root / "normal_parts_registered_live.json.xz")
    surplus = read(root / "normal_parts_recolored_parts_results.json.xz")
    data = (
        {s: read(archive / f"{s}.json.xz") for s in base}
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys():
        raise ValueError("Missing fit")
    raw = read(root / "normal_parts_partial_erasure_results.json.xz") if gated else data
    reports = {}
    for s, products in base.items():
        (product,) = [p for p, v in products.items() if v["route"] == "repeated"]
        baseline = products[product]
        prior = baseline["images"].copy()
        audit_surplus(prior, surplus[s])
        for k, (t, old, new, _) in surplus[s]["images"].items():
            if old != new:
                prior[k] = [t, *new]
        variants = evaluate(prior, raw[s])
        if gated:
            variants.update(restricted(prior, raw[s], data[s]))
        if live is not None:
            record = (
                json.loads((live / f"{s}-{product}.json").read_text())
                if live.is_dir()
                else read(live)[s]
            )
            verify_refit(record, baseline, variants["positive"])
        reports[s] = {
            m: dict(summarize(rows), changed=[k for k in rows if rows[k] != prior[k]])
            for m, rows in variants.items()
        }
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_partial_erasure_results.json.xz"),
    )
    parser.add_argument("--gated", action="store_true")
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.gated, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
