"""Count added alarms on empty predictions, including optional joint-review replay."""

import json
import sys
from pathlib import Path

from joint_conflict_audit import audit
from normal_parts.live_evaluate import report


def records(seed):
    tables = {}
    for p, k, n, _, _, h, a in map(
        str.split, Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    ):
        product = tables.setdefault(p, {})
        if k in product:
            raise ValueError("Repeated photo")
        product[k] = list(map(int, (n, h, a)))
    if len(tables) != 5 or sum(map(len, tables.values())) != 1568:
        raise ValueError("Incomplete baseline")
    return tables


def apply(tables, rows, mode, empty):
    if len(rows) != len(tables) or {r[0] for r in rows} != set(tables):
        raise ValueError("Missing or repeated product")
    result = {p: dict(items) for p, items in tables.items()}
    for p, fitted, size, changes in rows:
        if len(fitted) != 2 or size != len(empty[p]) or not changes.keys() <= empty[p]:
            raise ValueError("Unexpected coverage")
        for key, options in changes.items():
            n, _, a = tables[p][key]
            if set(options) != {"42", "7", "agreement", "intersection"}:
                raise ValueError("Missing comparison")
            for name, (actual, hit, area) in options.items():
                if (
                    actual != n
                    or not 0 <= hit <= min(actual, area)
                    or (name in ("42", "7") and not fitted[int(name == "7")] and area)
                ):
                    raise ValueError("Invalid prediction")
            for i in (1, 2):
                left, right, common, union = (
                    options[m][i] for m in ("42", "7", "intersection", "agreement")
                )
                if common > min(left, right) or union != (
                    left + right - common if options["intersection"][2] else 0
                ):
                    raise ValueError("Inconsistent agreement")
            if not a:
                result[p][key] = options[mode]
    return result


def compare(rows, joint):
    bases = {s: records(s) for s in (42, 7)}
    empty = {
        p: {k for k in items if any(not base[p][k][2] for base in bases.values())}
        for p, items in bases[42].items()
    }
    if joint:
        reference = list(
            map(json.loads, Path("joint_conflict_results.txt").read_text().splitlines())
        )
        if list(audit(joint)) != reference:
            raise ValueError("Joint control changed")
        for seed in (42, 7):
            bases[f"joint42_{seed}"] = {
                p: bases[42][p] | {k: v[f"last_{seed}"] for k, v in changes.items()}
                for p, _, changes in joint
            }
    for name, base in bases.items():
        for mode in ("original", "42", "7", "intersection", "agreement"):
            result = report(
                base if mode == "original" else apply(base, rows, mode, empty)
            )
            yield [
                name,
                mode,
                result["passed"],
                *[
                    [r[k] for k in ("pooled", "mean", "overlap", "healthy_alarms")]
                    for r in (
                        result["all"]["structural_anomalies"],
                        result["all"]["combined"],
                    )
                ],
            ]


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    joint = [
        json.loads(line)
        for path in sys.argv[2:]
        for line in Path(path).read_text().splitlines()
    ]
    for row in compare(rows, joint):
        print(json.dumps(row, allow_nan=False))
