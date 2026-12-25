"""Measure fine defect recovery, including false alarms on good products."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .role_rotation import select
from .verified_pair_results import validate

LEVELS = ("0.9", "0.98", "1.0")


def rotated(record, angles):
    prior = record["images"].copy()
    if record["active"]:
        if angles["images"].keys() != prior.keys():
            raise ValueError("Incomplete orientation coverage")
        for k, (t, proposals) in angles["images"].items():
            validate(prior[k], t)
            chosen = select(proposals, angles["limits"], "improved")
            if not prior[k][2] and chosen is not None:
                prior[k] = [t, *proposals[chosen][2]]
                validate(prior[k], t)
    return prior


def evaluate(prior, data, turns=False):
    if data["images"].keys() != prior.keys():
        raise ValueError("Incomplete test coverage")
    limits = data["limits"]
    if set(limits) != set(LEVELS) or any(
        len(row) != (1 if turns else 3) for row in limits.values()
    ):
        raise ValueError("Missing validation limits")
    for column in zip(*(limits[q] for q in LEVELS), strict=True):
        if not all(map(math.isfinite, column)) or sorted(column) != list(column):
            raise ValueError("Invalid validation limits")
    out = {"before": prior, **{q: prior.copy() for q in LEVELS}}
    for k, (t, masks) in data["images"].items():
        validate(prior[k], t)
        if not masks.keys() <= limits.keys():
            raise ValueError("Unknown threshold")
        previous = None
        for q in LEVELS:
            h, p = masks.get(q, (0, 0))
            validate([t, h, p], t)
            if previous is not None and not 0 <= previous[0] - h <= previous[1] - p:
                raise ValueError("Inconsistent nested masks")
            previous = h, p
            if q in masks and not p:
                raise ValueError("Empty region")
            if p and not prior[k][2]:
                out[q][k] = [t, h, p]
    return out


def run(root, archive, live, turns=False):
    angles = read(root / "normal_parts_role_rotation_results.json.xz")
    base = read(live)
    data = (
        {
            s: {p: read(archive / f"{s}-{p}.json.xz") for p in products}
            for s, products in base.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    expected = json.loads((root / "normal_parts_body_refit_results.json").read_text())
    for source in (base, data):
        if source.keys() != expected.keys() or any(
            source[s].keys() != v.keys() for s, v in expected.items()
        ):
            raise ValueError("Incomplete experiment")
    reports = {}
    for s, products in base.items():
        reports[s] = {}
        total = {}
        for p, record in products.items():
            prior = rotated(record, angles[s])
            variants = evaluate(prior, data[s][p], turns)
            reports[s][p] = {m: summarize(rows) for m, rows in variants.items()}
            for m, rows in variants.items():
                total.setdefault(m, {}).update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        reports[s]["overall"] = {m: summarize(rows) for m, rows in total.items()}
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_fine_surface_results.json.xz"),
    )
    parser.add_argument(
        "--live", type=Path, default=Path("normal_parts_registered_live.json.xz")
    )
    parser.add_argument("--turns", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live, args.turns),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
