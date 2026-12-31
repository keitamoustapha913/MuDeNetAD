"""Replay only disjoint inventory proposals on the paired five-product counts."""

import sys
from pathlib import Path

from inventory_review_audit import compare
from role_shortage_audit import evaluate
from travel_audit import records


def combined(roles, travel, shortage, seed, lines, method="observed"):
    if method not in {"observed", "trim"}:
        raise ValueError("Unknown outline")
    _, effects = compare(roles, travel, seed, lines)
    evaluate(shortage, seed, lines)
    updates = {}
    for product, runs in shortage.items():
        parts = runs[str(seed)]
        roles_fit = roles[product][str(seed)]
        if (parts is None) != (roles_fit is None):
            raise ValueError("Different role qualification")
        if parts is None:
            continue
        if parts[0] != roles_fit[0]:
            raise ValueError("Different expected inventory")
        for key, options in parts[2].items():
            if key in roles_fit[3]:
                raise ValueError("Overlapping reviews")
            updates[product, key] = options[method]
    revised = []
    for line in lines:
        p, k, n, b, c, h, a = line.split()
        if (p, k) in updates:
            _, hit, size = updates[p, k]
            delta = hit * (int(n) + int(a)) - int(h) * (int(n) + size)
            effects[p + "/" + k] = int(delta > 0) - int(delta < 0)
            line = f"{p} {k} {n} {b} {c} {hit} {size}"
        revised.append(line)
    return compare(roles, travel, seed, revised)[0], effects


if __name__ == "__main__":
    inputs = list(map(records, sys.argv[1:]))
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for method in ["trim", "observed"]:
            report, effects = combined(*inputs, seed, lines, method)
            print(
                seed,
                method,
                report["passed"],
                len(effects),
                [k for k, v in effects.items() if v < 0],
            )
            for p, metrics in {**report["products"], "all": report["all"]}.items():
                print(
                    p,
                    [
                        (round(m["pooled"], 5), round(m["mean"], 4))
                        for m in metrics.values()
                    ],
                )
