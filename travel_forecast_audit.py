"""Compare forecasts against the same warning areas and observed range control."""

import sys
from pathlib import Path

from travel_audit import records, replay
from travel_extent_audit import verify


def audit(reference, current, seed, lines):
    verify(reference, current, seed)
    for p, r in reference.items():
        if r["42"] is None:
            continue
        for key, row in r[str(seed)][2].items():
            if row["range"] != current[p][str(seed)][2][key]["observed"]:
                raise ValueError("Different range control")
    return replay(
        current, seed, lines, methods={"observed", "reachable", "median", "upper"}
    )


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
