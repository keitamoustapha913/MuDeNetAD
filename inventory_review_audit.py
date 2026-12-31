"""Combine independently measured reviews only when product routing is disjoint."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report
from role_territory_audit import replay as role_replay
from travel_audit import records
from travel_audit import replay as travel_replay


def compare(roles, travel, seed, lines):
    role_replay(roles, seed, lines)
    travel_replay(
        travel, seed, lines, methods={"observed", "median", "upper", "reachable"}
    )
    rows = {}
    effects = {}
    for p, r in roles.items():
        parts = r[str(seed)]
        space = travel[p].get(str(seed))
        if parts is not None and space is not None:
            raise ValueError("Both models active, need paired live review")
        if parts is not None:
            rows[p] = {k: v["network"] for k, v in parts[3].items()}
        elif space is not None:
            rows[p] = {k: v["reachable"] for k, v in space[2].items()}
        else:
            rows[p] = {}
    for line in lines:
        p, k, n, _, _, h, a = line.split()
        n, h, a = map(int, (n, h, a))
        if k not in rows[p]:
            rows[p][k] = [n, h, a]
            continue
        _, hit, size = rows[p][k]
        delta = hit * (n + a) - h * (n + size)
        effects[p + "/" + k] = int(delta > 0) - int(delta < 0)
    return report(rows), effects


if __name__ == "__main__":
    roles, travel = map(records, sys.argv[1:])
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        result, changes = compare(roles, travel, seed, lines)
        print(
            json.dumps(
                [seed, result["passed"], result["all"], changes], allow_nan=False
            )
        )
