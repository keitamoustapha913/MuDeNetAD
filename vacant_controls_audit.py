"""Recompute the effect of foreground controls on each seed's own eligible images."""

import json
import sys
from copy import deepcopy
from pathlib import Path

from vacant_area_audit import replay


def compare(products, controls, seed, lines):
    eligible = [(p, row) for p, row in products.items() if row is not None]
    if len(eligible) != 1:
        raise ValueError("Expected a single eligible inventory")
    name, row = eligible[0]
    if set(controls) != set().union(*row[2].values()):
        raise ValueError("Mismatched control keys")
    choices = {"labels", "42", "7", "agreement", "either", "bright"}
    if any(set(v) != choices for v in controls.values()):
        raise ValueError("Incomplete controls")
    result = {}
    for method in sorted(choices):
        copy = deepcopy(products)
        for key, record in copy[name][2][str(seed)].items():
            if record["both"] != controls[key][str(seed)]:
                raise ValueError("Neural result differs")
            record["both"] = controls[key][method]
        changes, report = replay(copy, seed, lines)["both"]
        result[method] = [
            changes,
            report["products"][name]["logical_anomalies"],
            report["all"]["combined"],
        ]
    return result


if __name__ == "__main__":
    products = dict(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    controls = json.loads(Path(sys.argv[2]).read_text())
    for seed in [42, 7]:
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        for method, (changes, logical, combined) in compare(
            products, controls, seed, lines
        ).items():
            print(
                seed,
                method,
                changes,
                *(
                    round(v, 4)
                    for v in (
                        logical["pooled"],
                        logical["mean"],
                        logical["precision"],
                        logical["recall"],
                        combined["pooled"],
                    )
                ),
            )
