"""Reconcile neural choices against the previously measured disjoint regions."""

import json
import sys
from pathlib import Path

from joint_inspector_audit import audit


def evaluate(rows, reference, lines):
    expected = {p: (seed, changes) for p, seed, _, _, changes in reference}
    if len(expected) != len(reference) or len(rows) != len(reference):
        raise ValueError("Missing or repeated reference")
    modes = {key: [] for key in ("peak", "total", "mean")}
    for product, seed, changes in rows:
        fit, known = expected[product]
        if seed != fit or changes.keys() != known.keys():
            raise ValueError("Different peak decisions")
        for key, answers in changes.items():
            if (
                "peak" not in answers
                or not answers.keys() <= modes.keys()
                or any(v != known[key] for v in answers.values())
            ):
                raise ValueError("Different alternative")
        size = sum(line.split()[0] == product for line in lines)
        for name, selections in modes.items():
            selections.append(
                [
                    product,
                    seed,
                    size,
                    {k: v[name] for k, v in changes.items() if name in v},
                ]
            )
    for name, selections in modes.items():
        _, result, effects = audit(selections, lines, 42)
        yield name, result, effects


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    reference = list(
        map(json.loads, Path("conflict_size_results.txt").read_text().splitlines())
    )
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    if len(rows) != 5 or len(lines) != 1568:
        raise ValueError("Incomplete evaluation")
    for mode, result, effects in evaluate(rows, reference, lines):
        print(mode, result["passed"], effects)
        for group, metrics in result["all"].items():
            print(group, metrics["pooled"], metrics["mean"], metrics["overlap"])
