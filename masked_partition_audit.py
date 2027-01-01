"""Reconcile region learning experiments with the same five-product test counts."""

import json
import sys
from pathlib import Path

from masked_inventory_audit import summarize


def load(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def collect(rows, controls, modes):
    keys = {(r[0], r[1]) for r in controls}
    expected = {(m, p, s) for m in modes for p, s in keys}
    if len(rows) != len(expected) or {(m, r[0], r[1]) for m, c, r in rows} != expected:
        raise ValueError("Incomplete partition comparison")
    sizes = {(r[0], r[1]): r[2:4] for r in controls}
    groups = {m: [] for m in modes}
    for mode, c, r in rows:
        if not 0 <= c <= 1 or r[2:4] != sizes[r[0], r[1]]:
            raise ValueError("Changed fit or impossible cohesion")
        groups[mode].append(r)
    return groups


def audit(rows, lines):
    controls = load("masked_inventory_results.txt")
    groups = collect(rows, controls, ("learned", "shuffled"))
    for name, data in {"squares": controls, **groups}.items():
        for result in summarize(data, lines):
            yield [name, *result]


if __name__ == "__main__":
    for value in audit(
        load(sys.argv[1]), Path("paired_fresh_42.txt").read_text().splitlines()
    ):
        print(json.dumps(value, allow_nan=False))
