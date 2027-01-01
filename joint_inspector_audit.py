"""Reconcile fresh review changes with a complete paired baseline."""

import argparse
import json
from pathlib import Path

from normal_parts.live_evaluate import report


def audit(rows, lines, seed):
    baseline = {}
    for line in lines:
        product, key, n, _, _, h, a = line.split()
        records = baseline.setdefault(product, {})
        if key in records:
            raise ValueError("Duplicate baseline")
        records[key] = list(map(int, (n, h, a)))
    if len(rows) != len(baseline) or {r[0] for r in rows} != set(baseline):
        raise ValueError("Missing or repeated collection")
    revised = {}
    effects = {}
    for product, fit, size, changes in rows:
        prior = baseline[product]
        if fit != seed or size != len(prior) or not changes.keys() <= prior.keys():
            raise ValueError("Different inspection inputs")
        revised[product] = prior | changes
        for key, (n, h, a) in changes.items():
            actual, hit, pred = prior[key]
            if n != actual or not pred or not a:
                raise ValueError("Changed annotation or alarm presence")
            delta = h * (actual + pred) - hit * (n + a)
            effects.setdefault(key.split("/")[0], [0, 0, 0])[
                1 + int(delta > 0) - int(delta < 0)
            ] += 1
    return report(baseline), report(revised), effects


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for path in args.paths
        for line in path.read_text().splitlines()
    ]
    lines = Path(f"paired_fresh_{args.seed}.txt").read_text().splitlines()
    if len(lines) != 1568 or len(rows) != 5:
        raise ValueError("Incomplete five-product evaluation")
    before, after, effects = audit(rows, lines, args.seed)
    print(
        json.dumps(
            {"baseline": before, "joint": after, "changes": effects}, allow_nan=False
        )
    )
