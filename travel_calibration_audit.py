"""Reconcile repeated forecasts and compute full paired results under calibration."""

import sys
from pathlib import Path

from travel_audit import records, replay
from travel_extent_audit import verify


def audit(reference, current, seed, lines):
    verify(reference, current, seed)
    for p, r in reference.items():
        if r["42"] is None:
            continue
        obs, original = r[str(seed)][1]
        repeated, values = current[p][str(seed)][1]
        if obs != repeated or [v[1] for v in original] != [v[0] for v in values]:
            raise ValueError("Different network forecast")
        for key, row in r[str(seed)][2].items():
            if row["reachable"] != current[p][str(seed)][2][key]["network"]:
                raise ValueError("Different network result")
    return replay(current, seed, lines, methods={"network", "constant", "adjusted"})


if __name__ == "__main__":
    reference, current = map(records, sys.argv[1:])
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for m, (effects, r) in sorted(audit(reference, current, seed, lines).items()):
            bag = r["products"]["screw_bag"]["logical_anomalies"]
            print(
                seed,
                m,
                effects,
                r["passed"],
                round(bag["pooled"], 4),
                round(bag["mean"], 3),
                [round(v["pooled"], 4) for v in r["all"].values()],
            )
