"""Measure the contribution of the area gate on verified disjoint warnings."""

import json
import sys
from pathlib import Path

from joint_inspector_audit import audit


def compare(rows, lines, seed):
    baseline = {
        (p, k): list(map(int, (n, h, a)))
        for p, k, n, _, _, h, a in map(str.split, lines)
    }
    if len(baseline) != len(lines):
        raise ValueError("Repeated baseline")
    for mode in ("all", "larger"):
        changes = []
        for product, s, n, count, alternatives in rows:
            if len(alternatives) > count or count > n:
                raise ValueError("Inconsistent selection count")
            selected = {}
            for key, proposal in alternatives.items():
                actual, hit, area = baseline[product, key]
                if (
                    not area
                    or proposal[0] != actual
                    or hit + proposal[1] > actual
                    or proposal[2] <= 0
                ):
                    raise ValueError("Impossible disjoint areas")
                if mode == "all" or proposal[2] > area:
                    selected[key] = proposal
            changes.append([product, s, n, selected])
        _, after, effects = audit(changes, lines, seed)
        yield mode, after, effects


if __name__ == "__main__":
    data = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    seed = data[0][1]
    lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    if len(lines) != 1568 or len(data) != 5:
        raise ValueError("Incomplete records")
    for mode, after, effects in compare(data, lines, seed):
        print(mode, after["passed"], effects)
        for group, metrics in after["all"].items():
            print(group, metrics["pooled"], metrics["mean"], metrics["overlap"])
