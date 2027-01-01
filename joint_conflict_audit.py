"""Verify order controls against earlier paired, inventory and outline measurements."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report
from partial_inventory_live import expected


def reconstruct(prior, updates, inventory, conflicts):
    names = {"inventory", "conflict"} | {
        f"{order}_{s}" for s in (42, 7) for order in ("first", "last", "joint")
    }
    if not (updates.keys() | inventory.keys() | conflicts.keys()) <= prior.keys():
        raise ValueError("Unpaired changes")
    tables = {name: dict(prior) for name in names}
    for key, variants in updates.items():
        n, _, a = prior[key]
        if not a or set(variants) != names:
            raise ValueError("Unexpected change or missing variant")
        for method, triple in variants.items():
            if (
                triple[0] != n
                or not 0 <= triple[1] <= min(n, triple[2])
                or triple[2] <= 0
            ):
                raise ValueError("Changed annotation or invalid counts")
            tables[method][key] = triple
    if (
        tables["inventory"] != prior | inventory
        or tables["conflict"] != prior | conflicts
    ):
        raise ValueError("Review differs from reference")
    return tables


def audit(rows):
    baseline = {}
    for line in Path("paired_fresh_42.txt").read_text().splitlines():
        p, k, n, _, _, h, a = line.split()
        baseline.setdefault(p, {})[k] = list(map(int, (n, h, a)))
    if (
        len(rows) != 5
        or {r[0] for r in rows} != set(baseline)
        or sum(map(len, baseline.values())) != 1568
    ):
        raise ValueError("Incomplete comparison")
    conflicts = {
        p: {k: v["disjoint"] for k, v in changes.items()}
        for p, _, changes in map(
            json.loads,
            Path("context_disagreement_results.txt").read_text().splitlines(),
        )
    }
    ref = {
        (s, p): scores["trim95"]
        for name in ("first", "boxes", "bags")
        for s, p, a, scores in map(
            json.loads, Path(f"boundary_joint_{name}.txt").read_text().splitlines()
        )
        if a == 42
    }
    tables = {}
    for p, seed, updates in rows:
        if seed != 42:
            raise ValueError("Unexpected inspector seed")
        tables[p] = reconstruct(baseline[p], updates, expected(p, seed), conflicts[p])
    for s in (42, 7):
        joint = {p: tables[p][f"joint_{s}"] for p in baseline}
        for order in ("joint", "first", "last"):
            records = {p: tables[p][f"{order}_{s}"] for p in baseline}
            result = report(records)
            if order == "joint":
                for p, groups in result["products"].items():
                    for group, v in groups.items():
                        measured = [
                            v[k]
                            for k in (
                                "actual_pixels",
                                "correct_pixels",
                                "predicted_pixels",
                                "count",
                                "overlap",
                                "mean",
                                "healthy",
                                "healthy_alarms",
                            )
                        ]
                        if measured != ref[s, p][group]:
                            raise ValueError("Boundary control mismatch")
            changes = {
                f"{p}/{k}": [joint[p][k], v]
                for p in records
                for k, v in records[p].items()
                if v != joint[p][k]
            }
            yield [
                s,
                order,
                result["passed"],
                {
                    g: [r[k] for k in ("pooled", "mean", "overlap", "healthy_alarms")]
                    for g, r in result["all"].items()
                },
                changes,
            ]


if __name__ == "__main__":
    rows = [
        json.loads(line)
        for path in sys.argv[1:]
        for line in Path(path).read_text().splitlines()
    ]
    for row in audit(rows):
        print(json.dumps(row, allow_nan=False))
