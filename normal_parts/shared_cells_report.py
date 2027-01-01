"""Recount learned occupancy versus color distance and shuffled cells."""

import json
from pathlib import Path

from .shared_extent_report import load, replay, report, summary


def read(seed):
    base = replay(*load(seed), "contract")
    eligible = {}
    for line in Path("shared_cells.txt").read_text().splitlines():
        p, n, payload = json.loads(line)
        if p in eligible or p not in base or n < 1:
            raise ValueError("Invalid collection")
        eligible[p] = payload
        if payload is None:
            continue
        _, limits, images, walls = payload
        names = set(limits) | {
            f"{s}_{k}" for s in ("42", "7") for k in ("joint", "bright")
        }
        if set(walls) != {"42", "7", "None"}:
            raise ValueError("Missing wall model")
        if images.keys() != base[p].keys() or any(
            not 0 <= a <= b for a, b in limits.values()
        ):
            raise ValueError("Invalid coverage or calibration")
        for key, (area, options) in images.items():
            if (
                area != base[p][key][0]
                or not options.keys() <= names
                or any(not 0 <= h <= min(area, a) or not a for h, a in options.values())
            ):
                raise ValueError("Invalid pixel counts")
    if eligible.keys() != base.keys():
        raise ValueError("Incomplete coverage")
    return base, eligible


def combine(base, eligible, method, exclusive):
    out = base.copy()
    for p, payload in eligible.items():
        if payload is None:
            continue
        out[p] = {
            k: [n, *opts[method]]
            if method in opts
            else [n, 0, 0]
            if exclusive
            else base[p][k]
            for k, (n, opts) in payload[2].items()
        }
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        base, eligible = read(seed)
        for exclusive in (True, False):
            for name in (
                "distance",
                f"{seed}_1",
                f"{seed}_0",
                f"{seed}_bright",
                f"{seed}_joint",
            ):
                stats = report(combine(base, eligible, name, exclusive))
                print(
                    seed,
                    exclusive,
                    name,
                    summary(stats["products"]["pushpins"]),
                    summary(stats["all"]),
                )
