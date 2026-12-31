"""Recompute neighbor and geometry results and check identical alert coverage."""

import json
import math
import sys
from pathlib import Path

from dense_region_audit import audit
from normal_parts.live_evaluate import score


def verify(base, report, matched):
    if set(report) != {"42", "7"}:
        raise ValueError("Incomplete fits")
    counts = {}
    for seed, methods in report.items():
        if set(methods) != {"geometry", "neighbors"}:
            raise ValueError("Missing context control")
        for trial in methods.values():
            sizes = trial["training_pieces"], trial["valid_pieces"]
            if (
                min(sizes) <= 0
                or not math.isfinite(trial["limit"])
                or counts.setdefault(seed, sizes) != sizes
            ):
                raise ValueError("Inconsistent region inventories")
            if matched and (
                set(trial["exchange"]) != {"any", "matched"}
                or any(
                    len(pair) != 2 or not all(0 <= v <= 1 for v in pair)
                    for pair in trial["exchange"].values()
                )
            ):
                raise ValueError("Missing exchange measurements")
            for key in ("piece", "class"):
                audit(base, trial[key])
            pieces = trial["piece"]["alerts"]
            shared = trial["class"]["alerts"]
            if set(pieces) != set(shared):
                raise ValueError("Expansion changed alarm decisions")
            for key, (_, hit, pred) in pieces.items():
                _, h, p = shared[key]
                if not 0 <= h - hit <= p - pred:
                    raise ValueError("Invalid expansion")
    return counts


def check(reference, unrestricted, matched):
    lines = reference.read_text().splitlines()
    expected = json.loads(lines[0])["products"]
    base = {}
    for line in lines[1:]:
        product, key, *values = line.split()
        group = base.setdefault(product, {})
        if key in group:
            raise ValueError("Duplicate reference")
        group[key] = list(map(int, values))
    if set(base) != set(expected):
        raise ValueError("Missing reference")
    for product, rows in base.items():
        if score(rows, "combined") != expected[product]["combined"]:
            raise ValueError("Changed reference")
    counts = {}
    for file in (unrestricted, matched):
        reports = list(map(json.loads, file.read_text().splitlines()))
        if len(reports) != len(base) or set(dict(reports)) != set(base):
            raise ValueError("Incomplete or duplicate reports")
        for product, r in reports:
            measured = verify(base[product], r, file == matched)
            if counts.setdefault(product, measured) != measured:
                raise ValueError("Region coverage changed across objectives")
    return counts


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:]))))
