"""Compare the same products and fixed upstream masks in each run."""

import json
from pathlib import Path

from boundary_affinity_check import summarize

LOGICAL = "logical_anomalies"
PHYSICAL = "structural_anomalies"
TARGETS = {LOGICAL: 80, PHYSICAL: 85, "combined": 80}


def compare(rows, seed, mixed, lines):
    products = list(dict.fromkeys(line.split()[0] for line in lines))
    if len(products) != 5 or [r[2] for r in rows] != products:
        raise ValueError("Unexpected product coverage")
    for s, m, product, source, changes, data in rows:
        if (s, m, source) != (seed, mixed, 42) or set(data) != {
            "prior",
            "trim",
            "add",
            "both",
        }:
            raise ValueError("Configuration mismatch")
        base = summarize([product, 42, {}], lines, methods=("prior",))[-1]["prior"]
        if base != data["prior"]:
            raise ValueError("Reference mismatch")
        for method, (table, effects) in data.items():
            if set(table) != set(TARGETS) or any(
                sum(v) > changes for v in effects.values()
            ):
                raise ValueError("Invalid group summaries")
            passed = sum(table[group][0] > target for group, target in TARGETS.items())
            delta = [
                round(table[g][i] - base[0][g][i], 5)
                for g, i in (
                    (LOGICAL, 0),
                    (PHYSICAL, 0),
                    (PHYSICAL, 1),
                    ("combined", 0),
                    ("combined", 1),
                    ("combined", 2),
                )
            ]
            yield product, method, passed, *delta, *effects.get(PHYSICAL, [0, 0])


if __name__ == "__main__":
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    for prefix in ("", "rot_"):
        for seed in (42, 7):
            for mode in (0, 1):
                path = Path(f"boundary_window_{prefix}{seed}_{mode}.txt")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for row in compare(rows, seed, bool(mode), lines):
                    if row[1] == "both":
                        print(prefix or "single", seed, mode, *row)
