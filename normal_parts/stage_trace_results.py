"""Audit chronological mask returns, including nested lookups and guard calls."""

import json
import lzma
import sys
from pathlib import Path

from .agreement_inspector import STARTS
from .proposal_bound import counts
from .substance_results import read
from .verified_pair_results import validate

SEEDS = ("42", "1007", "1017")


def audit(data, reference):
    if data.keys() != set(SEEDS):
        raise ValueError("Missing training start")
    for seed, rows in data.items():
        if rows.keys() != reference.keys():
            raise ValueError("Missing trace")
        offset, base = divmod(int(seed), 1000)
        index = 6 * offset + STARTS.index(base)
        for key, events in rows.items():
            t, h, p = counts(reference[key])
            if not events or events[-1][1] != [t, h[index], p[index]]:
                raise ValueError(f"Different final mask counts for {key}")
            for name, row in events:
                if not isinstance(name, str) or not name:
                    raise ValueError("Missing stage name")
                validate(row, t)


def report(data):
    errors = {}
    for key in data["42"]:
        if key.startswith("logical_anomalies/"):
            continue
        values = []
        for seed in SEEDS:
            t, h, p = data[seed][key][-1][1]
            values.append(t + p - 2 * h)
        errors[key] = max(values) - min(values)
    for key in sorted(errors, key=errors.get, reverse=True)[:10]:
        print(key, errors[key])
        for seed in SEEDS:
            print(
                seed, " ".join(f"{name}={h}/{p}" for name, (_, h, p) in data[seed][key])
            )


if __name__ == "__main__":
    path = Path("normal_parts_stage_trace.json.xz")
    if len(sys.argv) > 1:
        data = {s: read(Path(sys.argv[1]) / f"{s}.json.xz") for s in SEEDS}
    else:
        data = read(path)
    audit(data, read(Path("normal_parts_twelve_votes.json.xz")))
    if len(sys.argv) > 1:
        with lzma.open(path, "xt") as f:
            json.dump(data, f)
    report(data)
